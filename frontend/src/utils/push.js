import API from "../api/apiClient";

// Notifications on this phone or laptop, also while the site is closed (public/sw.js shows them).

export const canPush = "serviceWorker" in navigator && "PushManager" in window && "Notification" in window;

const ready = async () => {
  await navigator.serviceWorker.register("/sw.js");
  return navigator.serviceWorker.ready;
};

const toBytes = (key) => {
  const text = atob(key.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(text, (c) => c.charCodeAt(0));
};

const current = async () => {
  const registration = canPush && await navigator.serviceWorker.getRegistration();
  return registration ? registration.pushManager.getSubscription() : null;
};

const subscribe = async () => {
  const { key } = await API.getPushKey();
  if (!key) throw new Error("The server cannot send notifications yet");
  const applicationServerKey = toBytes(key);
  const registration = await ready();
  let subscription = await registration.pushManager.getSubscription();
  const usedKey = subscription?.options.applicationServerKey;
  if (usedKey && String(new Uint8Array(usedKey)) !== String(applicationServerKey)) { // the server has a new one
    await subscription.unsubscribe();
    subscription = null;
  }
  subscription ||= await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey });
  await API.subscribeToPush(subscription.toJSON());
};

// "on", "off", "blocked" in the browser's settings, or "none" where there are no notifications
export const pushState = async () => {
  if (!canPush) return "none";
  if (Notification.permission === "denied") return "blocked";
  return (await current()) && Notification.permission === "granted" ? "on" : "off";
};

// Asks the browser for permission, so it has to follow a tap. Returns the new state.
export const turnOnPush = async () => {
  const answer = await Notification.requestPermission();
  if (answer !== "granted") return answer === "denied" ? "blocked" : "off";
  await subscribe();
  return "on";
};

export const turnOffPush = async () => {
  const subscription = await current();
  if (!subscription) return;
  await subscription.unsubscribe();
  await API.unsubscribeFromPush(subscription.endpoint);
};

// When the site opens: a device with notifications on belongs to whoever is signed in now
export const keepPush = async () => {
  if (API.getCurrentUser() && await pushState() === "on") await subscribe();
};
