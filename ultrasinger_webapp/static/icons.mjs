const paths = {
    plus: 'M12 5v14M5 12h14',
    close: 'M6 6l12 12M6 18 18 6',
    play: 'M6 4l13 8-13 8z',
    pause: 'M6 4h3v16H6zM15 4h3v16h-3z',
    upload: 'M12 15V3m-5 5 5-5 5 5M4 13v5q0 3 3 3h10q3 0 3-3v-5',
    download: 'M12 3v12m-5-5 5 5 5-5M4 16v2q0 3 3 3h10q3 0 3-3v-2',
    folder: 'M2 7V5q0-2 2-2h6l3 3h7q2 0 2 2v10q0 2-2 2H4q-2 0-2-2zM2 10h20',
    link: 'M10 14l4-4M7 10l-2 2a5 5 0 0 0 7 7l2-2m3-3 2-2a5 5 0 0 0-7-7l-2 2',
    sliders: 'M3 6h3m5 0h10M3 18h10m5 0h3M3 12h9m5 0h4M6 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M12 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M14 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
    document: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 13h8M8 17h5',
    voice: 'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0zM5 11v1a7 7 0 0 0 14 0v-1M12 19v3',
    tempo: 'M2 12h5l3-9 4 18 3-9h5',
    lyrics: 'M4 6h16M4 10h11M4 14h16M4 18h8',
    pitch: 'M2 10v4m4-8v12m4-15v18m4-14v10m4-12v14m4-9v4',
    music: 'M9 18V5l12-2v13M9 9l12-2M9 18a3.5 2.8 0 1 1-7 0 3.5 2.8 0 1 1 7 0M21 16a3.5 2.8 0 1 1-7 0 3.5 2.8 0 1 1 7 0',
    check: 'M4 13l5 5L20 6',
    error: 'M12 5v9m0 4v1',
    next: 'M9 6l6 6-6 6'
};

export function icon(name) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', paths[name]);
    svg.append(path);
    return svg;
}

for (const node of document.querySelectorAll('[data-icon]')) node.append(icon(node.dataset.icon));
