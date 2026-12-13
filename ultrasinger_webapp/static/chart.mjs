const order = ['preparing', 'separating', 'analyzing', 'transcribing', 'pitching', 'writing', 'done'];

export function stageIndex(stage) {
    if (stage === 'starting' || stage === 'downloading') return 0;
    return order.indexOf(stage);
}

export function parseChart(text) {
    text = text.trimStart();
    const number = value => Number(value.replace(',', '.'));
    const bpm = number(text.match(/^#BPM:([^\r\n]+)/mi)?.[1] ?? '');
    const gap = number(text.match(/^#GAP:([^\r\n]+)/mi)?.[1] ?? '') / 1000;
    if (!Number.isFinite(bpm) || bpm <= 0 || !Number.isFinite(gap)) return [];
    // The exported BPM already includes UltraSinger's timing multiplier.
    const tick = 15 / bpm;
    const lines = [];
    let notes = [];
    function closeLine() {
        if (!notes.length) return;
        const text = notes.map(note => note.text).join('').trim();
        if (text) lines.push({start: notes[0].start, end: notes.at(-1).end, text, notes});
        notes = [];
    }
    for (const row of text.split(/\r?\n/)) {
        if (/^(-|E)/.test(row)) closeLine();
        const match = row.match(/^[:*FRG]\s+(-?\d+)\s+(\d+)\s+(-?\d+)\s(.*)$/);
        if (!match) continue;
        const start = gap + Number(match[1]) * tick;
        notes.push({start, end: start + Number(match[2]) * tick, text: match[4]});
    }
    closeLine();
    return lines;
}
