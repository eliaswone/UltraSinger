import {icon} from './icons.mjs';
import {activityFor, stageIndex} from './chart.mjs';
import {preview, resetPlayer} from './player.mjs';
import {clock, durations, remaining, originLabel} from './timing.mjs';

const $ = id => document.getElementById(id);
const jobs = new Map();
const prefs = $('preferences');
let selectedId;
let files = [];
let localUrl;
let links = false;
let busy = false;
let episodes = [];
let online = false;
let options = {whisper:'small', demucs:'htdemucs', metadata_source:'tags', max_line_chars:40};
try {
    options.output_folder = localStorage.getItem('studio.outputFolder') || '';
} catch {
    options.output_folder = '';
}
const labels = {
    pending: 'En cola', processing: 'En proceso', completed: 'Completada',
    failed: 'Error', cancelled: 'Cancelada'
};

// Two mirrored audio marks frame the file picker, not a measured waveform.
for (const side of ['before', 'after']) {
    const mark = make('span', '', 'levels');
    for (const height of [5,10,7,17,28,13,22,10,36,51,29,17,43,65,41,23,14,30,18,8]) {
        const bar = make('span');
        bar.style.height = height + 'px';
        mark.append(bar);
    }
    document.querySelector('.wave i')[side](mark);
}
const stages = [
    ['upload', 'Preparación', 'Importar el audio y leer sus datos'],
    ['voice', 'Separación de voz', 'Aislar la voz y la instrumental'],
    ['tempo', 'Ritmo y tonalidad', 'Detectar el tempo y la clave'],
    ['lyrics', 'Sincronización', 'Ajustar la letra a la voz'],
    ['pitch', 'Melodía', 'Identificar las notas de cada sílaba'],
    ['music', 'Exportación', 'Generar el paquete UltraStar']
];

function make(tag, text, style) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (style) node.className = style;
    return node;
}

function notify(message = '') {
    $('notice').hidden = !message;
    $('notice').textContent = message;
}

async function api(url, data, method = data ? 'POST' : 'GET') {
    const init = {method};
    if (data instanceof FormData) init.body = data;
    else if (data) {
        init.headers = {'Content-Type': 'application/json'};
        init.body = JSON.stringify(data);
    }
    const response = await fetch('/api/' + url, init);
    if (!response.ok) {
        const problem = await response.json().catch(() => null);
        throw new Error(typeof problem?.detail === 'string' ? problem.detail : 'No se pudo completar la operación.');
    }
    return response.json();
}

$('motion').onclick = () => {
    const paused = document.body.classList.toggle('motion-paused');
    const label = paused ? 'Reanudar animaciones' : 'Pausar animaciones';
    $('motion').setAttribute('aria-label', label);
    $('motion').title = label;
    $('motion').replaceChildren(icon(paused ? 'play' : 'pause'));
};

function showStages(job) {
    // Repeated snapshots must not restart motion or repeat live announcements.
    const stateKey = [job?.status, job?.stage].join(':');
    if ($('stages').dataset.state === stateKey) return;
    $('stages').dataset.state = stateKey;
    const activity = activityFor(job?.status, job?.stage);
    $('activity').hidden = !activity;
    $('activity-message').textContent = activity?.message || '';
    $('phase').textContent = activity?.phase || '';
    const current = stageIndex(job?.stage);
    const stopped = ['failed', 'cancelled'].includes(job?.status);
    $('status').textContent = job ? ({completed:'Completado', cancelled:'Cancelado'}[job.status] || labels[job.status]) : 'En espera';
    $('status').className = job?.status || '';
    $('stages').replaceChildren(...stages.map(([symbol, title, caption], i) => {
        const done = current > i;
        const active = current === i;
        const row = make('li', '', done ? 'done' : active ? stopped ? 'stopped' : 'active' : '');
        const marker = make('span', '', 'marker');
        marker.append(icon(done ? 'check' : active && stopped ? 'error' : symbol));
        const text = make('div');
        const state = done ? 'Completada' : active ? labels[job.status] : 'Pendiente';
        text.append(make('strong', title), make('span', state, 'reader'), make('small', caption));
        if (active) row.setAttribute('aria-current', 'step');
        const timer = make('span', '', 'duration');
        timer.hidden = true;
        row.append(marker, text, timer);
        return row;
    }));
}

function showTiming(job) {
    const now = Date.now() / 1000;
    const start = job?.report?.starts?.preparing ?? Date.parse(job?.started_at) / 1000;
    $('timing').hidden = !Number.isFinite(start);
    const timers = $('stages').querySelectorAll('.duration');
    const times = job ? durations(job, now) : {};
    for (const [i, timer] of timers.entries()) {
        const key = Object.keys(times).find(stage => stageIndex(stage) === i);
        timer.hidden = !key;
        if (key) timer.textContent = times[key] < 1 && !timer.closest('.active') ? '< 1 s' : clock(times[key]);
    }
    if ($('timing').hidden) return;
    const end = job.report?.ended ?? (job.finished_at ? Date.parse(job.finished_at) / 1000 : now);
    $('elapsed').textContent = clock(end - start);
    $('estimate').hidden = job.status !== 'processing';
    const left = remaining(job, jobs.values(), now);
    $('remaining').textContent = left == null ? 'Sin estimación' : '≈ ' + clock(left);
}

function history() {
    const list = $('jobs');
    if (!jobs.size) {
        const empty = make('p', 'Aquí aparecerán tus conversiones.', 'empty');
        empty.prepend(icon('music'));
        list.replaceChildren(empty);
        return;
    }
    list.querySelector('.empty')?.remove();
    const sorted = [...jobs.values()].sort((a,b) => b.created_at.localeCompare(a.created_at));
    for (const [index, job] of sorted.entries()) {
        let button = $(job.id);
        if (!button) {
            button = make('button', '', 'job');
            button.id = job.id;
            button.append(icon('music'), make('strong'), make('span'), icon('next'));
            button.onclick = () => openJob(job.id);
            list.insertBefore(button, list.children[index] || null);
        }
        const phase = stages[stageIndex(job.stage)]?.[1];
        button.children[1].textContent = job.title;
        button.children[2].textContent = job.status === 'processing' && phase ? phase : labels[job.status];
        button.children[2].className = job.status;
        button.setAttribute('aria-current', job.id === selectedId);
    }
}

function showJob(job) {
    $('heading').textContent = job.title;
    showStages(job);
    showTiming(job);
    const origin = originLabel(job.report?.lyrics_origin);
    $('origin').hidden = !origin;
    $('origin').querySelector('strong').textContent = origin;
    $('origin').querySelector('span').hidden = !origin || job.report.lyrics_origin.startsWith('whisper');
    const output = job.report?.output_path;
    const failed = job.report?.export_error;
    $('export').hidden = !output && !failed;
    $('export').classList.toggle('failed', Boolean(failed));
    $('export').textContent = failed
        ? 'No se pudo copiar la canción a la carpeta elegida. Comprueba los permisos y el espacio disponible. Puedes descargar el ZIP.'
        : output ? 'Guardado en ' + output : '';
    $('action').hidden = job.status === 'completed';
    $('action').textContent = ['pending','processing'].includes(job.status) ? 'Cancelar' : 'Reintentar';
    $('failure').hidden = job.status !== 'failed';
    $('failure').textContent = 'La conversión se detuvo. Revisa el registro y vuelve a intentarlo. ' + (job.error || '').split('\n')[0];
    $('download').hidden = job.status !== 'completed';
    $('download').href = '/api/jobs/' + job.id + '/download';
    preview(job);
}

function openJob(id) {
    selectedId = id;
    notify();
    $('local').pause();
    $('composer').hidden = Boolean(id);
    $('new').hidden = $('review').hidden = !id;
    if (id) showJob(jobs.get(id));
    else {
        resetPlayer();
        $('heading').textContent = 'Crear karaoke';
        showStages();
        showTiming();
    }
    history();
    $('heading').focus({preventScroll:true});
    window.scrollTo(0,0);
}

$('new').onclick = () => openJob();
$('action').onclick = async () => {
    const id = selectedId;
    const retry = ['failed','cancelled'].includes(jobs.get(id).status);
    $('action').disabled = true;
    try {
        const result = await api('jobs/' + id + (retry ? '/retry' : '/cancel'), null, 'POST');
        if (retry) {
            if (!jobs.has(result.id)) jobs.set(result.id, result);
            if (selectedId === id) openJob(result.id);
        }
    } catch (error) { notify(error.message); }
    finally { $('action').disabled = false; }
};

$('log').onclick = async () => {
    const id = selectedId;
    $('logs').showModal();
    $('log-text').textContent = 'Cargando registro…';
    try {
        const res = await fetch('/api/jobs/' + id + '/log');
        if (!res.ok) throw new Error();
        const text = await res.text();
        if (id === selectedId) $('log-text').textContent = text || 'El motor aún no ha escrito en el registro.';
    } catch { $('log-text').textContent = 'No se pudo leer el registro.'; }
};

for (const button of document.querySelectorAll('[data-close]')) {
    button.onclick = () => button.closest('dialog').close();
}
$('settings').onclick = () => {
    for (const field of prefs.elements) {
        if (field.type === 'checkbox') field.checked = Boolean(options[field.name]);
        else if (field.name) field.value = options[field.name];
    }
    validateFolder();
    $('options').showModal();
};
function validateFolder() {
    const folder = $('folder').value.trim();
    const root = $('root').textContent;
    const outside = folder.startsWith('/') && root !== '/' && folder !== root && !folder.startsWith(root + '/');
    const relative = folder.startsWith(root + '/') ? folder.slice(root.length + 1) : folder;
    const invalid = relative.split('/').some(part => part.startsWith('.') && part !== '.');
    $('folder').setCustomValidity(invalid || outside ? 'Elige una carpeta dentro de ' + root + ', sin rutas ocultas ni «..».' : '');
}
$('folder').oninput = validateFolder;
prefs.onsubmit = () => {
    options = Object.fromEntries(new FormData(prefs));
    options.output_folder = options.output_folder.trim();
    try {
        localStorage.setItem('studio.outputFolder', options.output_folder);
    } catch {
        notify('La carpeta se usará solo mientras esta página siga abierta.');
    }
    options.max_line_chars = Number(options.max_line_chars);
    for (const checkbox of prefs.querySelectorAll('input[type=checkbox]')) options[checkbox.name] = checkbox.checked;
    update();
};

function mode(useLinks) {
    links = useLinks;
    $('urls-panel').hidden = !links;
    $('files-panel').hidden = links;
    $('tab-files').setAttribute('aria-pressed', !links);
    $('tab-urls').setAttribute('aria-pressed', links);
    $('file-option').disabled = links;
    if (links) {
        $('local').pause();
        if ($('source').value === 'file') $('source').value = 'auto';
    }
    notify();
    update();
}
$('tab-files').onclick = () => mode(false);
$('tab-urls').onclick = () => mode(true);

function listen(file) {
    if (localUrl) URL.revokeObjectURL(localUrl);
    $('local').removeAttribute('src');
    if (file) {
        localUrl = URL.createObjectURL(file);
        $('local').src = localUrl;
    }
    $('local').load();
}

function selection() {
    $('drop').hidden = !!files.length;
    $('selection').hidden = !files.length;
    $('selection-title').textContent = files.length === 1 ? 'Una canción' : files.length + ' canciones';
    $('selected').replaceChildren(...files.map((file, i) => {
        const row = make('div', '', 'bar');
        const title = make('button', file.name, 'quiet name');
        title.type = 'button';
        title.prepend(icon('play'));
        title.onclick = () => {
            listen(file);
            $('local').play().catch(() => notify('No se pudo reproducir el archivo en este navegador.'));
        };
        const remove = make('button', '', 'quiet');
        remove.type = 'button';
        remove.setAttribute('aria-label', 'Quitar ' + file.name);
        remove.append(icon('close'));
        remove.onclick = () => {
            files.splice(i, 1);
            selection();
            (files.length ? $('add') : $('drop')).focus();
        };
        row.append(title, remove);
        return row;
    }));
    listen(files[0]);
    update();
}

function addFiles(incoming) {
    notify();
    for (const file of incoming) {
        if (!/\.(mp3|wav|flac|m4a|ogg|opus|aac|wma|mp4|mkv|webm|avi|mov)$/i.test(file.name)) {
            notify('Formato no admitido: ' + file.name);
        } else if (!files.some(f => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified)) {
            files.push(file);
        }
    }
    selection();
}
$('drop').onclick = $('add').onclick = () => $('audio-files').click();
$('audio-files').onchange = e => {
    addFiles(e.target.files);
    e.target.value = '';
};
$('files-panel').ondragover = event => {
    event.preventDefault();
    $('files-panel').classList.add('over');
};
$('files-panel').ondragleave = () => $('files-panel').classList.remove('over');
$('files-panel').ondrop = event => {
    event.preventDefault();
    $('files-panel').classList.remove('over');
    if (!busy) addFiles(event.dataTransfer.files);
};

const urls = () => $('urls').value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
function update() {
    const source = $('source').value;
    $('lyric-field').hidden = source !== 'file';
    $('hint').textContent = {
        file: 'Selecciona una sola canción y su letra. Elige el idioma si lo conoces.',
        auto: 'Se busca la letra en LRCLIB, en el audio y en Lyrics.ovh. Whisper ayuda a sincronizarla y solo aporta el texto si no hay una letra compatible.',
        whisper: 'Whisper transcribirá la voz sin consultar un proveedor de letras.'
    }[source];
    const valid = links ? episodes.length ? episodes.some(e => e.input.checked) : urls().length
        : source === 'file' ? files.length === 1 && $('lyrics').files.length : files.length;
    $('start').disabled = busy || !valid || !online;
    $('output-choice').hidden = !options.output_folder;
    $('output-choice').textContent = 'Carpeta de salida: ' + options.output_folder;
    $('start').setAttribute('aria-busy', busy);
    $('start').querySelector('span').textContent = busy ? 'Enviando…' : 'Crear karaoke';
    $('read-feed').disabled = busy || urls().length !== 1;
    $('import-feed').disabled = busy;
}
$('lyrics').onchange = $('source').onchange = update;
$('urls').oninput = () => {
    episodes = [];
    $('episodes').hidden = true;
    update();
};

async function readFeed(file) {
    notify();
    const url = $('urls').value.trim();
    const form = new FormData();
    if (file) form.append('file',file);
    busy = true;
    update();
    $('episodes').hidden = false;
    $('episodes').textContent = 'Leyendo RSS…';
    episodes = [];
    try {
        const data = await (file ? api('rss/upload',form) : api('rss/preview',{url}));
        if (url !== $('urls').value.trim()) return;
        $('episodes').replaceChildren(make('strong', data.feed_title || 'RSS'));
        for (const item of data.items) {
            const label = make('label', '', 'check');
            const input = make('input');
            input.type = 'checkbox';
            input.onchange = update;
            label.append(input, make('span',item.title));
            $('episodes').append(label);
            episodes.push({input, item});
        }
        if (!episodes.length) $('episodes').textContent = 'No hay episodios disponibles en esta fuente.';
    } catch (err) {
        $('episodes').hidden = true;
        notify(err.message);
    } finally { busy = false; update(); }
}
$('read-feed').onclick = () => readFeed();
$('import-feed').onclick = () => $('feed-file').click();
$('feed-file').onchange = e => {
    if (e.target.files.length) readFeed(e.target.files[0]);
    e.target.value = '';
};

function upload(opts) {
    const data = new FormData();
    files.forEach(file => data.append('files',file));
    data.append('options',JSON.stringify(opts));
    if (opts.lyrics_source === 'file') data.append('lyrics',$('lyrics').files[0]);
    return new Promise((resolve,reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST','/api/jobs');
        xhr.responseType = 'json';
        xhr.upload.onprogress = e => {
            if (e.lengthComputable) {
                $('upload').hidden = false;
                $('upload').value = e.loaded * 100 / e.total;
            }
        };
        xhr.onload = () => xhr.status === 201 ? resolve(xhr.response)
            : reject(new Error(xhr.response?.detail || 'No se pudieron subir los archivos.'));
        xhr.onerror = () => reject(new Error('Se interrumpió la subida. Comprueba la conexión.'));
        xhr.send(data);
    });
}

$('composer').onsubmit = async event => {
    event.preventDefault();
    if (busy) return;
    notify();
    const opts = {...options, lyrics_source:$('source').value};
    if (!opts.output_folder) delete opts.output_folder;
    if ($('lang').value) opts.language = $('lang').value;
    busy = true;
    update();
    $('composer').inert = true;
    try {
        const data = await (!links ? upload(opts) : episodes.length
            ? api('jobs/rss', {items:episodes.filter(e => e.input.checked).map(e => e.item),options:opts})
            : api('jobs/urls',{urls:urls(),options:opts}));
        for (const job of data.jobs) if (!jobs.has(job.id)) jobs.set(job.id,job);
        files = [];
        $('lyrics').value = $('urls').value = '';
        $('urls').oninput();
        selection();
        openJob(data.jobs[0].id);
    } catch (err) { notify(err.message); }
    finally {
        $('composer').inert = false;
        $('upload').hidden = true;
        busy = false;
        update();
    }
};

async function system() {
    try {
        const sys = await api('system');
        $('root').textContent = sys.export_root || '';
        for (const name of ['whisper','demucs']) {
            const field = prefs.elements[name];
            field.replaceChildren(...sys[name + '_models'].map(value => new Option(value,value)));
            field.value = options[name];
        }
        $('device').textContent = sys.device || 'CPU';
        if (!sys.ffmpeg_ok) notify('No se encontró FFmpeg. Comprueba su instalación antes de convertir.');
        online = true;
    } catch {
        $('connection').textContent = 'Sin conexión';
        online = false;
    }
    update();
}

function receive(job) {
    const stored = jobs.get(job.id);
    // A snapshot requested before a live update can arrive after it.
    if (stored && (stored.progress > job.progress || !['processing', 'pending'].includes(stored.status))) return;
    jobs.set(job.id, job);
}

async function refresh() {
    try {
        const data = await api('jobs');
        for (const job of data) receive(job);
        history();
        if (selectedId) showJob(jobs.get(selectedId));
    } catch {
        if (!jobs.size) $('jobs').replaceChildren(make('p','No se pudo cargar la cola. Reintentando…','empty'));
    }
}

showStages();
update();
await Promise.all([system(), refresh()]);
const events = new EventSource('/api/events');
events.onopen = () => {
    $('connection').textContent = 'Motor local';
    $('connection').className = 'online';
    if (!online) system();
};
events.onmessage = event => {
    const {job} = JSON.parse(event.data);
    receive(job);
    history();
    if (job.id === selectedId) showJob(jobs.get(job.id));
};
events.onerror = () => {
    $('connection').className = '';
    $('connection').textContent = 'Reconectando…';
};
setInterval(() => {
    const job = jobs.get(selectedId);
    if (job?.status === 'processing' && !document.hidden) showTiming(job);
}, 1000);
setInterval(() => {
    if (events.readyState !== EventSource.OPEN || [...jobs.values()].some(j => ['pending','processing'].includes(j.status))) {
        refresh();
        if (!online) system();
    }
}, 5000);
