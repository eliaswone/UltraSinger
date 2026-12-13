import {parseChart} from './chart.mjs';

const $ = id => document.getElementById(id);
const audio = $('audio');
const labels = {original: 'Original', vocals: 'Voz', instrumental: 'Instrumental'};
let request;
let currentJob;
let previous;
let currentTrack;
let lyrics = [];
let lastLine = -1;
let frame;

export function resetPlayer() {
    request?.abort();
    previous = currentJob = currentTrack = null;
    audio.pause();
    audio.removeAttribute('src');
    audio.load();
    $('tracks').replaceChildren();
    $('lines').replaceChildren();
    $('player').hidden = $('sync').hidden = $('audio-error').hidden = true;
    lyrics = [];
    lastLine = -1;
}

function play() {
    audio.play().catch(error => {
        if (error.name !== 'AbortError') $('audio-error').hidden = false;
    });
}

function switchTrack(kind, url) {
    if (kind === currentTrack && audio.getAttribute('src') === url) return;
    currentTrack = kind;
    for (const button of $('tracks').children) {
        button.setAttribute('aria-pressed', button.dataset.track === kind);
    }
    const position = audio.currentTime;
    const resume = !audio.paused;
    $('audio-error').hidden = true;
    audio.src = url;
    audio.onloadedmetadata = () => {
        audio.currentTime = Math.min(position, audio.duration);
        if (resume) play();
    };
}

function showLyrics(text) {
    lyrics = parseChart(text);
    $('sync').hidden = !lyrics.length;
    if (!lyrics.length) {
        $('preview-note').textContent = 'El archivo no contiene versos con tiempos válidos. Puedes escuchar las pistas.';
        return;
    }
    for (const line of lyrics) {
        const button = document.createElement('button');
        const time = document.createElement('time');
        const seconds = Math.max(0, Math.floor(line.start));
        time.textContent = Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
        const words = document.createElement('span');
        line.spans = line.notes.map(note => {
            const span = document.createElement('span');
            span.textContent = note.text;
            words.append(span);
            return span;
        });
        button.append(time, words);
        button.onclick = () => {
            audio.currentTime = Math.max(0, line.start);
            play();
        };
        line.button = button;
        $('lines').append(button);
    }
    highlight();
}

function highlight() {
    const time = audio.currentTime;
    const index = lyrics.findIndex(line => line.start <= time && time < line.end);
    if (lastLine !== index) {
        if (lastLine !== -1) {
            lyrics[lastLine].button.removeAttribute('aria-current');
            lyrics[lastLine].spans.forEach(span => span.classList.remove('sing'));
        }
        if (index !== -1) {
            const button = lyrics[index].button;
            button.setAttribute('aria-current', 'true');
            const container = $('lines');
            if (!container.matches(':focus-within, :hover')) {
                container.scrollTop = button.offsetTop - (container.clientHeight - button.offsetHeight) / 2;
            }
        }
        lastLine = index;
    }
    if (index !== -1) {
        const line = lyrics[index];
        line.notes.forEach((note, i) => line.spans[i].classList.toggle('sing', time >= note.start && time < note.end));
    }
}

function tick() {
    highlight();
    if (!audio.paused) frame = requestAnimationFrame(tick);
}
audio.onplay = () => {
    $('local').pause();
    cancelAnimationFrame(frame);
    tick();
};
audio.onpause = () => cancelAnimationFrame(frame);
audio.onseeked = highlight;
audio.onerror = () => { if (currentTrack) $('audio-error').hidden = false; };

export async function preview(job) {
    if (currentJob !== job.id) resetPlayer();
    const key = [job.id, job.stage, job.status].join(':');
    if (previous === key) return;
    currentJob = job.id;
    previous = key;
    request?.abort();
    request = new AbortController();
    const {signal} = request;
    $('preview-note').textContent = 'Buscando pistas…';
    try {
        const response = await fetch('/api/jobs/' + job.id + '/preview', {signal});
        if (!response.ok) throw new Error();
        const clips = await response.json();
        if (signal.aborted) return;
        for (const [kind, label] of Object.entries(labels)) {
            let button = $('tracks').querySelector('[data-track="' + kind + '"]');
            if (!clips[kind]) {
                if (job.status === 'completed') button?.remove();
                continue;
            }
            if (!button) {
                button = document.createElement('button');
                $('tracks').append(button);
            }
            button.dataset.track = kind;
            button.textContent = label;
            button.setAttribute('aria-pressed', currentTrack === kind);
            button.onclick = () => switchTrack(kind, clips[kind]);
            if (currentTrack === kind || !currentTrack || !clips[currentTrack]) switchTrack(kind, clips[kind]);
        }
        $('player').hidden = !currentTrack;
        const running = ['pending', 'processing'].includes(job.status);
        $('preview-note').textContent = running
            ? 'Las pistas aparecerán al separarse la voz. La letra se sincroniza al terminar.'
            : currentTrack ? '' : 'No hay pistas disponibles para esta conversión.';
        if (clips.chart) {
            const chart = await fetch(clips.chart, {signal});
            if (!chart.ok) throw new Error();
            const text = await chart.text();
            if (!signal.aborted) showLyrics(text);
        }
    } catch {
        if (signal.aborted) return;
        previous = null;
        $('preview-note').textContent = 'No se pudo cargar la vista previa. Vuelve a abrir la conversión.';
    }
}
