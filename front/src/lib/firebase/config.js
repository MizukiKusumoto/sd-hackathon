/**
 * @see {@link https://firebase.google.com/docs/web/learn-more#config-object}<br>
 */
export const firebaseConfig = {
  apiKey: 'AIzaSyDeGmGkXNpkS36eiA-uQ8TU8RkE1wRKQaM',
  authDomain: 'boxwood-tree-441508-p9.firebaseapp.com',
  projectId: 'boxwood-tree-441508-p9',
  storageBucket: 'boxwood-tree-441508-p9.firebasestorage.app',
  messagingSenderId: '339434014817',
  appId: '1:339434014817:web:3a96d75216edc0d33f8220',
  measurementId: 'G-8J1NPLEC7J',
};
// When deployed, there are quotes that need to be stripped
Object.keys(firebaseConfig).forEach((key) => {
  const configValue = firebaseConfig[key] + '';
  if (configValue.charAt(0) === '"') {
    firebaseConfig[key] = configValue.substring(1, configValue.length - 1);
  }
});
