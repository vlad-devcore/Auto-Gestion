// ══════════════════════════════════════════════════
// ELEKTRA VENDEDOR PRO — Service Worker
// Permite uso offline y carga instantánea
// ══════════════════════════════════════════════════

const CACHE_NAME = 'elektra-pro-v1';

// Archivos que se guardan en el dispositivo para uso sin internet
const ARCHIVOS = [
  '/index.html',
  '/mensaje.html',
  '/manifest.json',
  '/icon-192.png',
  '/icon-512.png',
  'https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,700;1,9..40,400&display=swap',
  'https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js',
];

// Instalar: guardar archivos en caché
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => {
      // Guardamos los archivos locales primero (críticos)
      return cache.addAll(['/index.html', '/mensaje.html', '/manifest.json'])
        .then(() => {
          // Intentamos cachear recursos externos (si falla, no importa)
          return Promise.allSettled(
            ARCHIVOS.slice(3).map(url =>
              cache.add(url).catch(() => {/* silencioso */})
            )
          );
        });
    })
  );
  self.skipWaiting();
});

// Activar: limpiar cachés viejos
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(
        keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

// Fetch: primero caché, luego red (offline-first)
self.addEventListener('fetch', event => {
  // Solo interceptar GET
  if (event.request.method !== 'GET') return;

  event.respondWith(
    caches.match(event.request).then(cached => {
      if (cached) return cached;

      // No está en caché, buscar en red y guardar
      return fetch(event.request)
        .then(response => {
          // Solo cachear respuestas válidas
          if (!response || response.status !== 200 || response.type === 'opaque') {
            return response;
          }
          const clone = response.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(event.request, clone));
          return response;
        })
        .catch(() => {
          // Sin red y sin caché — mostrar página de error offline si es navegación
          if (event.request.mode === 'navigate') {
            return caches.match('/index.html');
          }
        });
    })
  );
});
