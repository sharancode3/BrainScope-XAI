"""Run against the audit server with requests, Pillow, PyMuPDF and Playwright/Chrome."""
import csv
import io
import json
from pathlib import Path

import fitz
import requests
from PIL import Image
from playwright.sync_api import expect, sync_playwright

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = 'http://127.0.0.1:8877'
http = requests.Session()


def get(route):
    response = http.get(BASE + route, timeout=30)
    response.raise_for_status()
    return response


health = get('/api/health').json()
assert health['engine_ready'] and health['models_loaded'] == ['selected']
metrics = get('/api/metrics').json()
labels = ['Mild Demented', 'Moderate Demented', 'Non Demented', 'Very Mild Demented']
assert metrics['classes'] == labels and metrics['selected_model']['validation_accuracy'] == .975
with (ROOT / 'Dataset/splits/splits.csv').open() as manifest:
    rows = list(csv.DictReader(manifest))
assert all(labels[int(row['label'])] == row['class_name'].replace('_', ' ') for row in rows)
valid = {ROOT / row['image_path'] for row in rows if row['split'] == 'validation'}
samples = get('/api/sample-images').json()
assert len(samples) == 12 and all(Path(item['path']) in valid and item['thumbnail_b64'] for item in samples)
for path in [ROOT / next(row['image_path'] for row in rows if row['split'] == 'test'), ROOT / 'README.md']:
    assert http.post(BASE+'/api/analyze-sample', json={'sample_path': str(path)}).status_code == 403
for name, content, status in [('bad.jpg', bytes(500), 400), ('bad.txt', b'text', 400), ('big.png', bytes(10485761), 413)]:
    assert http.post(BASE+'/api/analyze', files={'file': (name, content)}).status_code == status
assert get('/api/download-phase1-report').content.startswith(b'%PDF')
path = Path(samples[0]['path']); jpeg = path.read_bytes(); png = io.BytesIO()
with Image.open(path) as source:
    source.save(png, 'PNG')
print('HTTP identity, all gallery paths, 6400 labels, negative cases and historical download passed', health, flush=True)

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel='chrome')
    page = browser.new_page(viewport={'width':1440,'height':900}, accept_downloads=True)
    errors, alerts = [], []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
    page.on('requestfailed', lambda req: errors.append((req.url, req.failure)))
    page.on('response', lambda res: errors.append((res.status,res.url)) if res.status >= 400 else None)
    page.on('dialog', lambda dialog: (alerts.append(dialog.message), dialog.accept()))
    page.goto(BASE,wait_until='networkidle'); expect(page.locator('.sample-chip')).to_have_count(12)
    expect(page.locator('#top-status-text')).to_contain_text('1 Selected'); expect(page.locator('#btn-analyze')).to_be_disabled()
    page.click('#nav-btn-gradcam'); expect(page.locator('#gradcam-empty-state')).to_be_visible()
    page.locator('#gradcam-empty-state button').click(); page.locator('.sample-chip').first.click()

    def analyze(endpoint):
        with page.expect_response(lambda res: res.url == BASE+endpoint) as event:
            page.click('#btn-analyze')
        response = event.value; assert response.ok
        result = response.json(); assert list(result['models']) == ['selected']
        model = result['models']['selected']; assert list(model['probabilities']) == labels
        assert abs(sum(model['probabilities'].values())-1) < .00001
        expect(page.locator('.model-stat-card')).to_have_count(1); expect(page.locator('.prob-row')).to_have_count(4)
        expect(page.locator('.model-stat-card')).to_contain_text(model['name']); expect(page.locator('#matrix-table-body tr')).to_have_count(1)
        expect(page.locator('.m-footer-stat')).to_contain_text('98.23%'); expect(page.locator('.m-pred-conf')).to_contain_text('uncalibrated softmax')
        return result

    result = analyze('/api/analyze-sample'); orig = result['models']['selected']; page.screenshot(path=OUT/'desktop-analysis.png')
    page.click('#btn-jump-gradcam')
    for mode, key in [('heatmap','heatmap_b64'),('preprocessed','preprocessed_b64'),('overlay','overlay_b64')]:
        page.click(f'[data-mode={mode}]'); image=page.locator('#xai-img-baseline'); expect(image).to_have_attribute('src',orig['visualizations'][key]); assert image.evaluate('e=>e.naturalWidth')==224
        page.click('.btn-inspect-zoom'); expect(page.locator('#modal-image-display')).to_have_attribute('src',image.get_attribute('src')); page.keyboard.press('Escape'); expect(page.locator('dialog')).to_be_hidden()
    page.locator('#cam-opacity').fill('65'); page.wait_for_function("document.querySelector('#xai-img-baseline').src.startsWith('data:image/png')")
    page.click('#nav-btn-benchmarks'); expect(page.locator('#tab-benchmarks')).to_contain_text('previously consulted'); expect(page.locator('#tab-benchmarks')).to_contain_text('96.56%')
    for figure in page.locator('.panel-img').all():
        assert figure.evaluate('e=>e.naturalWidth')>=2000; figure.click();expect(page.locator('#modal-image-display')).to_have_attribute('src',figure.evaluate('e=>e.src'));page.locator('.modal-footer button').click()
    page.click('#nav-btn-roadmap'); expect(page.locator('#tab-roadmap')).to_contain_text('543 groups');page.click('#nav-btn-analysis')
    for name, mime, content in [('validation.jpg','image/jpeg',jpeg),('validation & repeat.png','image/png',png.getvalue())]:
        page.set_input_files('#file-input',{'name':name,'mimeType':mime,'buffer':content});expect(page.locator('#preview-filename')).to_have_text(name)
        result=analyze('/api/analyze'); assert result['models']['selected']['predicted_class']==orig['predicted_class']; assert result['filename']==name
    run_id=result['run_id']; assert get('/api/history').json()[0]['run_id']==run_id
    with page.expect_download(timeout=30000) as event:
        page.click('#btn-download-run-report')
    event.value.save_as(OUT/'browser-report.pdf'); assert (OUT/'browser-report.pdf').read_bytes()==get('/api/report/'+run_id).content
    with fitz.open(OUT/'browser-report.pdf') as doc:
        text=' '.join(pg.get_text() for pg in doc); assert all(item in text for item in [run_id,'validation & repeat.png','97.50%','98.23%','uncalibrated','previously consulted'])
        assert len(doc)==2 and [len(pg.get_images()) for pg in doc]==[2,3]
        for idx,pg in enumerate(doc,1): pg.get_pixmap().save(OUT/f'final-page-{idx}.png')
    for name,mime,data,reason in [('bad.txt','text/plain',b'bad','format'),('bad.jpg','image/jpeg',bytes(500),'corrupt'),('big.png','image/png',bytes(10485761),'10 MiB')]:
        page.set_input_files('#file-input',{'name':name,'mimeType':mime,'buffer':data});page.wait_for_function('currentFile===null'); assert reason in alerts[-1]; expect(page.locator('#btn-analyze')).to_be_disabled()
    page.reload(wait_until='networkidle');expect(page.locator('#btn-analyze')).to_be_disabled();expect(page.locator('#results-container')).to_be_hidden()
    page.set_viewport_size({'width':375,'height':812});
    for tab in ['gradcam','benchmarks','roadmap','analysis']:
        page.click('#btn-toggle-sidebar');page.click('#nav-btn-'+tab);expect(page.locator('#tab-'+tab)).to_be_visible();assert page.evaluate('document.documentElement.scrollWidth')==375
        bounds=page.locator('#tab-'+tab+' .intro-right').bounding_box();assert bounds['x']+bounds['width']<=376
        page.screenshot(path=OUT/f'mobile-{tab}.png')
    assert not errors, errors
    print('Chrome sample, both uploads, all modes/figures, opacity, modal, report download, history, invalid inputs, refresh and mobile passed; console/network errors:',errors,flush=True)
    browser.close()