"""Read historical test metrics from the checkpoint-associated files supplied by the authors."""
import hashlib
import json
import math
from pathlib import Path
from model_registry import ROOT

METRICS = ('dice','positive_dice','iou','pixel_recall','case_recall','specificity','f1')

def manifest():
    return {m['id']:m for m in json.loads((ROOT/'selected_models.json').read_text(encoding='utf-8'))}

def pneumocast_lite_test_row(m, row):
    # Optional author-supplied test results for the exact selected RW-T run.
    # No validation values are substituted for missing test results.
    checkpoint = ROOT / m['destination']
    sidecar = checkpoint.with_suffix('.results.json')
    # Manuscript Table 10 (p. 36): exact RW-T seed 2026 at validation-tuned settings.
    # No individual overlap or pixel-recall values are reported in that table.
    if m['seed'] == 2026 and m['sha256'] == '4296870058b84260c1a683432afdbf78f791b1aad0adee35bab215d421f68040':
        tp, fn, fp, tn = 166, 124, 19, 1063
        row['metrics'].update(case_recall=tp/(tp+fn), specificity=tn/(tn+fp), f1=2*tp/(2*tp+fp+fn))
        row.update(test_images=tp+fn+fp+tn, source='FYP_rebuttal.pdf: Table 10 p. 36 (seed 2026); Tables 5 p. 22 and 8 p. 31 (asterisked three-seed means)', operating_point='Validation-tuned test results; deployed PneumoCAST-Lite uses default thresholds. Asterisked values are three-seed means, not seed 2026 scores.')
        row['paper_mean_fallback'] = {'dice': 0.8593, 'positive_dice': 0.4148, 'iou': 0.8419, 'pixel_recall': 0.5649}
        row['paper_mean_seeds'] = [42, 123, 2026]
    if not sidecar.is_file():
        return row
    try:
        data = json.loads(sidecar.read_text(encoding='utf-8-sig'))
        if (data['seed'] != 2026 or data['best_epoch'] != 4 or
                data['eval_resolution'] != 512 or data['tta_hflip'] is not True):
            raise ValueError('Expected RW-T seed 2026, epoch 4, resolution 512, flip TTA')
        h = hashlib.sha256()
        with checkpoint.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                h.update(chunk)
        if h.hexdigest() != m['sha256']:
            raise ValueError('Checkpoint hash does not match selected model')
        a = data['test']
        keys = ('dice_imagewise_mean','dice_positive_mean','iou_imagewise_mean','pixel_recall','case_sensitivity','case_specificity','case_f1')
        values = {k:a.get(v) for k,v in zip(METRICS,keys)}
        if any(v is not None and (not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 1) for v in values.values()):
            raise ValueError('Invalid test metric')
        if any(values[k] is None for k in ('dice','positive_dice','iou','case_recall','specificity','f1')):
            raise ValueError('Missing test metrics')
        if not isinstance(a['n_images'],int) or a['n_images'] <= 0:
            raise ValueError('Invalid test image count')
        row.update(metrics=values,test_images=a['n_images'],source=str(sidecar.relative_to(ROOT)),operating_point='Author-supplied validation-tuned test results (run metadata checked; provenance not independently verified)')
    except (OSError,ValueError,KeyError,TypeError) as e:
        row['operating_point'] = 'PneumoCAST-Lite test sidecar rejected: ' + str(e)
    return row


def get_reported():
    out=[]
    for id,m in manifest().items():
        row={'model_id':id,'model':m['name'],'seed':m['seed'],'source':m.get('metadata'),'operating_point':'Reported validation-tuned test results' if m.get('metadata') else 'Not supplied','metrics':dict.fromkeys(METRICS),'test_images':None}
        if m.get('metadata'):
            p=ROOT/m['metadata']; data=json.loads(p.read_text(encoding='utf-8'))
            if id=='pneumocast':
                a=data['test']; keys=('dice_imagewise_mean','dice_positive_mean','iou_imagewise_mean',None,'case_sensitivity','case_specificity','case_f1');row['test_images']=a.get('n_images')
            else:
                a=data['test_tuned']; keys=('dice','dice_pos','iou','pixel_recall','case_recall','case_specificity','case_f1');row['test_images']=data.get('n_test')
            row['metrics']={k:a.get(v) if v else None for k,v in zip(METRICS,keys)}
        if id == 'pneumocast_lite':
            row = pneumocast_lite_test_row(m, row)
        out.append(row)
    return out

def match_reported(model_id, checkpoint):
    m=manifest().get(model_id)
    if not m or not m.get('metadata'): return False
    try:
        if (ROOT/m['metadata_destination']).read_bytes() != (ROOT/m['metadata']).read_bytes(): return False
        h=hashlib.sha256()
        with Path(checkpoint).open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        return h.hexdigest()==m['sha256']
    except OSError: return False
