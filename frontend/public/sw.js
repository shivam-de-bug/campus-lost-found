// Shows notifications, also while the site is closed. It stores no pages.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("push", (event) => {
  let news = {};
  try { news = event.data.json(); } catch { /* shown without words of its own */ }
  event.waitUntil(self.registration.showNotification(news.title || "404 Found", {
    body: news.body || "You have a new alert",
    icon: "/app-icon-192.png",
  }));
});

// Opens the alerts: in the site if it is open, else in a new window
self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  event.waitUntil((async () => {
    const [open] = await self.clients.matchAll({ type: "window" });
    if (!open) return self.clients.openWindow("/notifications");
    open.postMessage({ open: "/notifications" });
    return open.focus();
  })());
});
