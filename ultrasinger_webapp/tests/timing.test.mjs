import test from 'node:test';
import assert from 'node:assert/strict';
import {clock, durations, remaining, originLabel} from '../static/timing.mjs';

const live = {status:'processing', source_type:'upload', options:{whisper:'small'},
    report:{starts:{preparing:100, separating:120}}};

test('phase clocks tick through refreshes, freeze on termination and leave skipped phases blank', () => {
    assert.equal(clock(3661.8), '1:01:01');
    assert.equal(clock(5.3), '00:05');
    assert.deepEqual(durations(live, 129), {preparing:20, separating:9});
    const report = {starts:{...live.report.starts, transcribing:140}, ended:151};
    for (const status of ['completed','cancelled','failed']) {
        assert.deepEqual(durations({status,report}, 900), {preparing:20, separating:20, transcribing:11});
    }
    assert.deepEqual(durations({status:'completed'}, 900), {});
});

test('ETA uses the median from matching successful conversions and never shows a negative countdown', () => {
    const past = seconds => ({...live, status:'completed', report:{starts:{preparing:0, separating:10}, ended:seconds+10}});
    const history = [past(200),past(55),past(60),{...past(10),options:{whisper:'large'}},{...past(3),status:'failed'}];
    assert.equal(remaining(live,history,130),50);
    assert.equal(remaining(live,history,210),null);
    assert.equal(remaining(live,[],130),null);
    assert.equal(remaining(past(12),history,130),null);
});

test('origin identifies the text actually retained, not just the provider requested', () => {
    assert.equal(originLabel('whisper'), 'Transcripción de Whisper');
    assert.equal(originLabel('lyrics.ovh'), 'Lyrics.ovh');
    assert.equal(originLabel('whisper+lrclib'), 'Whisper con correcciones de LRCLIB');
    assert.equal(originLabel('file'), 'Archivo de letra');
    assert.equal(originLabel('embedded'), 'Letra integrada en el audio');
    assert.equal(originLabel(undefined), '');
});
