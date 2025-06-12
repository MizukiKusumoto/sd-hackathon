importScripts('https://www.gstatic.com/firebasejs/9.15.0/firebase-app.js');
importScripts('https://www.gstatic.com/firebasejs/9.15.0/firebase-auth.js');
importScripts(
  'https://www.gstatic.com/firebasejs/9.15.0/firebase-installations.js'
);

// this is set during install
let firebaseConfig;

self.addEventListener('install', (event) => {
  // extract firebase config from query string
  const serializedFirebaseConfig = new URL(location).searchParams.get(
    'firebaseConfig'
  );

  if (!serializedFirebaseConfig) {
    throw new Error(
      'Firebase Config object not found in service worker query string.'
    );
  }

  try {
    firebaseConfig = JSON.parse(serializedFirebaseConfig);
  } catch (error) {
    console.error('Failed to parse Firebase config:', error);
    return;
  }
});

self.addEventListener('fetch', (event) => {
  const { origin } = new URL(event.request.url);
  if (origin !== self.location.origin) return;
  event.respondWith(fetchWithFirebaseHeaders(event.request));
});

async function fetchWithFirebaseHeaders(request) {
  const app = initializeApp(firebaseConfig);
  const auth = getAuth(app);
  const installations = getInstallations(app);
  const headers = new Headers(request.headers);
  const [authIdToken, installationToken] = await Promise.all([
    getAuthIdToken(auth),
    getToken(installations),
  ]);
  headers.append('Firebase-Instance-ID-Token', installationToken);
  if (authIdToken) headers.append('Authorization', `Bearer ${authIdToken}`);
  const newRequest = new Request(request, { headers });
  return await fetch(newRequest);
}

async function getAuthIdToken(auth) {
  await auth.authStateReady();
  if (!auth.currentUser) return;
  return await getIdToken(auth.currentUser);
}
