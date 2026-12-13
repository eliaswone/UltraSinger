import test from 'node:test';
import assert from 'node:assert/strict';
import {activityFor, parseChart, stageIndex} from '../static/chart.mjs';

test('UltraStar quarter beats, GAP in milliseconds, syllables and line breaks', () => {
    const lines = parseChart('\uFEFF#BPM:120,0\r\n#GAP:250\n: 0 2 3 Ho\n* 2 2 4 la \nF 4 2 3 sol\n- 6\nR 8 2 7 Luz\nE');
    assert.deepEqual(lines.map(l => [l.start, l.end, l.text]), [[.25, 1, 'Hola sol'], [1.25, 1.5, 'Luz']]);
    assert.equal(lines[0].notes[1].start, .5);
    assert.deepEqual(parseChart('#BPM:0\n: 1 1 1 oops'), []);
});

test('each engine stage maps to its ordered step, never advances on failure', () => {
    const phases = ['preparing','separating','analyzing','transcribing','pitching','writing','done'];
    assert.deepEqual(phases.map(stageIndex), [0,1,2,3,4,5,6]);
    assert.equal(stageIndex('queued'), -1);
    assert.equal(stageIndex('failed'), -1);
});

test('live activity follows the actual stage and stops on every terminal state', () => {
    assert.deepEqual(activityFor('pending', 'queued'), {message:'Esperando turno', phase:''});
    const names = ['preparing', 'separating', 'analyzing', 'transcribing', 'pitching', 'writing'];
    assert.deepEqual(names.map(name => activityFor('processing', name).phase),
        names.map((_, i) => 'Fase ' + (i + 1) + ' de 6'));
    assert.equal(activityFor('processing', 'separating').message, 'Separando voz e instrumental');
    assert.equal(activityFor('processing', 'downloading').message, 'Descargando el audio');
    assert.equal(activityFor('processing', 'unknown').phase, '');
    for (const status of ['completed','cancelled','failed']) {
        assert.equal(activityFor(status, 'pitching'), null);
    }
});
