const sources = {
    whisper:'Transcripción de Whisper', lrclib:'LRCLIB', 'lyrics.ovh':'Lyrics.ovh',
    embedded:'Letra integrada en el audio', file:'Archivo de letra'
};

export function originLabel(origin) {
    if (origin?.startsWith('whisper+')) {
        const name = sources[origin.slice(8)];
        return name ? 'Whisper con correcciones de ' + name : '';
    }
    return sources[origin] || '';
}

export function clock(seconds) {
    const total = Math.max(0, Math.floor(seconds));
    const pad = n => String(n).padStart(2, '0');
    const hours = Math.floor(total / 3600);
    return (hours ? hours + ':' : '') + pad(Math.floor(total / 60) % 60) + ':' + pad(total % 60);
}

export function durations(job, now) {
    const entries = Object.entries(job.report?.starts || {}).sort((a,b) => a[1] - b[1]);
    const elapsed = {};
    for (const [i, [stage, start]] of entries.entries()) {
        const end = entries[i+1]?.[1] ?? job.report.ended ?? now;
        elapsed[stage] = Math.max(0, end - start);
    }
    return elapsed;
}

const workload = ['whisper','demucs','force_cpu','disable_separation','lyrics_source'];

export function remaining(job, history, now) {
    if (job.status !== 'processing' || !job.report?.starts) return null;
    const starts = job.report.starts;
    const phase = Object.keys(starts).at(-1);
    const samples = [];
    for (const other of history) {
        if (other.status !== 'completed' || other.source_type !== job.source_type) continue;
        if (workload.some(key => (job.options?.[key] || false) !== (other.options?.[key] || false))) continue;
        const start = other.report?.starts?.[phase];
        if (start != null && other.report.ended > start) samples.push(other.report.ended - start);
    }
    if (!samples.length) return null;
    samples.sort((a,b) => a - b);
    const mid = Math.floor(samples.length / 2);
    const median = (samples[mid] + samples[Math.floor((samples.length - 1) / 2)]) / 2;
    const left = median - Math.max(0, now - starts[phase]);
    return left > 0 ? Math.ceil(left) : null;
}
