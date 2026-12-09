"""Bounded, sequential archive processing using the existing analysis pipeline."""
import base64
import csv
import io
import logging
import re
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image

MAX_ARCHIVE_BYTES = 100 * 1024**2
MAX_EXPANDED_BYTES = 200 * 1024**2
MAX_IMAGE_BYTES = 10 * 1024**2
MAX_IMAGES = 100
MAX_MEMBERS = 500
MAX_OUTPUT_BYTES = 512 * 1024**2
NOTE = ('Research use only. Experimental severity is predicted lesion pixels / '
        '(0.4 x total mask pixels) x 100, with an assumed lung-area denominator. '
        'Not a clinically validated severity, diagnosis or treatment recommendation. '
        'An empty prediction does not exclude pneumothorax. Predictions are not ground truth.')
FIELDS = ['image', 'status', 'model', 'predicted_lesion', 'image_area_percent',
          'experimental_severity_percent', 'left_lung_ratio_percent', 'right_lung_ratio_percent',
          'inference_ms', 'mask', 'overlay', 'error']
log = logging.getLogger('pneumovision')


def csv_safe(value):
    # Prevent spreadsheet formula interpretation of untrusted archive filenames.
    if isinstance(value, str) and (value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t','\r','\n'))):
        return "'" + value
    return value


def decode_png(url):
    return base64.b64decode(url.split(',', 1)[1], validate=True)


def composite(images):
    with Image.open(io.BytesIO(decode_png(images['original']))) as im, Image.open(io.BytesIO(decode_png(images['overlay']))) as overlay:
        base = im.convert('RGBA')
        layer = overlay.convert('RGBA')
        layer.putalpha(layer.getchannel('A').point(lambda v: round(v * .55)))
        out = io.BytesIO()
        Image.alpha_composite(base, layer).convert('RGB').save(out, format='PNG')
        return out.getvalue()


def candidates(archive):
    entries = archive.infolist()
    if len(entries) > MAX_MEMBERS:
        raise ValueError(f'ZIP contains too many entries (maximum {MAX_MEMBERS}).')
    if sum(i.file_size for i in entries) > MAX_EXPANDED_BYTES:
        raise ValueError('ZIP exceeds 200 MiB of uncompressed data.')
    chosen = []
    for i in entries:
        # Never extract archive paths. Only read regular image members by ZipInfo.
        name = PurePosixPath(i.filename.replace('\\','/'))
        if i.is_dir() or '__MACOSX' in name.parts or name.name.startswith('._'):
            continue
        if name.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        chosen.append(i)
    if not chosen:
        raise ValueError('ZIP contains no PNG or JPEG images.')
    if len(chosen) > MAX_IMAGES:
        raise ValueError(f'ZIP contains more than {MAX_IMAGES} images; split it into smaller archives.')
    return chosen


def process_batch(raw, model_id, analyze):
    """Return a temporary ZIP path plus aggregate counts. Caller removes file."""
    if not raw or len(raw) > MAX_ARCHIVE_BYTES:
        raise ValueError('Choose a nonempty ZIP no larger than 100 MiB.')
    tmp = None
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = candidates(archive)
            with tempfile.NamedTemporaryFile(prefix='pneumovision-batch-', suffix='.zip', delete=False) as f:
                tmp = Path(f.name)
            rows = []
            output_bytes = 0
            with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as result:
                for index, info in enumerate(entries, 1):
                    row = {'image': info.filename, 'model': model_id, 'status':'failed'}
                    try:
                        if info.flag_bits & 1:
                            raise ValueError('Encrypted image member is unsupported.')
                        if stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK:
                            raise ValueError('Symbolic links are unsupported.')
                        if info.file_size <= 0 or info.file_size > MAX_IMAGE_BYTES:
                            raise ValueError('Image must be nonempty and no larger than 10 MiB.')
                        with archive.open(info) as member:
                            data = member.read(MAX_IMAGE_BYTES + 1)
                        if len(data) > MAX_IMAGE_BYTES:
                            raise ValueError('Image exceeds 10 MiB.')
                        prediction = analyze(data, model_id)
                        m = prediction['measurement']
                        ratios = m.get('lung_wise_ratio') or {}
                        mask = decode_png(prediction['images']['mask'])
                        overlay = composite(prediction['images'])
                    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, NotImplementedError) as e:
                        # Invalid inputs get explicit errors; model internals stay in server logs.
                        if isinstance(e, ValueError):
                            row['error'] = str(e)[:500]
                        else:
                            log.exception('Batch image execution/read failed')
                            row['error'] = 'Image could not be read or processed; see server terminal.'
                        rows.append(row)
                        continue
                    except Exception:
                        log.exception('Batch image execution failed')
                        row['error'] = 'Model execution failed; see server terminal.'
                        rows.append(row)
                        continue
                    if output_bytes + len(mask) + len(overlay) > MAX_OUTPUT_BYTES:
                        raise ValueError('Result archive exceeds 512 MiB; split the input into smaller ZIP files.')
                    output_bytes += len(mask) + len(overlay)
                    stem = PurePosixPath(info.filename.replace('\\','/')).stem
                    stem = re.sub(r'[^a-zA-Z0-9_-]', '_', stem)[:80] or 'image'
                    key = f'{index:04d}_{stem}'
                    mask_path, overlay_path = f'masks/{key}.png', f'overlays/{key}.png'
                    result.writestr(mask_path, mask)
                    result.writestr(overlay_path, overlay)
                    row.update(status='ok', model=prediction['model'], predicted_lesion=m['predicted_lesion'],
                               image_area_percent=m['image_area_percent'],
                               experimental_severity_percent=m['legacy_area_estimate_percent'],
                               left_lung_ratio_percent=ratios.get('left'), right_lung_ratio_percent=ratios.get('right'),
                               inference_ms=prediction['timing']['adapter_ms'], mask=mask_path, overlay=overlay_path)
                    rows.append(row)
                    del prediction, data, mask, overlay
                table = io.StringIO(newline='')
                writer = csv.DictWriter(table, fieldnames=FIELDS)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: csv_safe(v) for k,v in row.items()})
                result.writestr('results.csv', table.getvalue().encode('utf-8-sig'))
                result.writestr('README.txt', NOTE + '\nNon-image members are ignored. Inference is sequential (batch size 1).\nOverlay opacity: 55%.\n')
            ok = sum(r['status']=='ok' for r in rows)
            return tmp, len(rows), ok, sum(r.get('predicted_lesion') is True for r in rows)
    except zipfile.BadZipFile as e:
        if tmp: tmp.unlink(missing_ok=True)
        raise ValueError('Invalid or damaged ZIP archive.') from e
    except BaseException:
        if tmp: tmp.unlink(missing_ok=True)
        raise
