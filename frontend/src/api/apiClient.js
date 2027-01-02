import { hideProgress, withProgress } from "../utils/progress";
import { forgetDrafts } from "../utils/reportDraft";

// API Client for 404 Found Backend
// Configure the backend URL - adjust based on your deployment

// Signed links to uploaded photos, keyed by filename ("qr:<token>" for QR codes). <img> tags can't
// send the login, so the server puts these in its responses: originals or blurred copies,
// depending on who is asking. Without a link no photo is served.
const photoLinks = new Map();

// Alerts read or cleared on this page. A list that was already on its way must not bring them back.
const readAlerts = new Set();
const clearedAlerts = new Set();

const rememberPhotoLinks = (records) => {
  (records || []).forEach((record) => {
    Object.entries(record?.photo_links || {}).forEach(([name, path]) => photoLinks.set(name, path));
  });
};

// Every endpoint needs a login. When it has expired, go back to the sign-in page.
const authFetch = async (url, options) => {
  const response = await fetch(url, options);
  if (response.status === 401 && window.location.pathname !== "/login") {
    hideProgress();
    API.logout({ keepDrafts: true }); // for after signing in again
    rememberReturnPath();
    window.location.assign("/login");
  }
  return response;
};

// Someone who scanned a QR tag, opened a shared item or was on the campus map comes back to it after signing in.
const RETURN_KEY = "returnTo";
export const rememberReturnPath = () => {
  const { pathname, search } = window.location;
  if (/^\/(qr|item)\//.test(pathname)) sessionStorage.setItem(RETURN_KEY, pathname);
  if (pathname === "/campus-map") sessionStorage.setItem(RETURN_KEY, pathname + search);
};
export const getReturnPath = () => {
  const path = sessionStorage.getItem(RETURN_KEY) || "";
  return /^\/((qr|item)\/[\w.-]+|campus-map(\?(place|to)=[a-z0-9-]+)?)$/.test(path) ? path : "";
};
export const clearReturnPath = () => sessionStorage.removeItem(RETURN_KEY);

// The server's own reason if it gave one, else "HTTP 5xx" when it broke, else the given words.
const problem = async (response, fallback) => {
  const { detail } = await response.json().catch(() => ({}));
  if (typeof detail === "string") return new Error(detail);
  return new Error(response.status >= 500 ? `HTTP ${response.status}` : fallback);
};

const API = {
  // Use the current domain if deployed together, otherwise specify backend URL
  baseURL: import.meta.env.VITE_API_URL || window.location.origin,

  getHeaders(extraHeaders = {}) {
    const headers = { ...extraHeaders };
    const token = localStorage.getItem("token");
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    return headers;
  },

  async login(email, password) {
    try {
      const response = await fetch(`${this.baseURL}/api/auth/login`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ email, password })
      });
      
      if (!response.ok) {
        throw await problem(response, "Invalid credentials");
      }
      
      const data = await response.json();
      if (data.token) {
        localStorage.setItem("token", data.token);
        localStorage.setItem("user", JSON.stringify(data.user));
      }
      return data;
    } catch (error) {
      console.error("Login API error:", error);
      throw error;
    }
  },

  // After Google: the address holds a code that gives the login once
  async finishGoogleLogin(code) {
    const response = await fetch(`${this.baseURL}/api/auth/oauth-exchange`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
    });
    if (!response.ok) throw await problem(response, "Google sign-in failed");
    const data = await response.json();
    localStorage.setItem("token", data.token);
    localStorage.setItem("user", JSON.stringify(data.user));
    return data;
  },

  async getMe() {
    try {
      const response = await authFetch(`${this.baseURL}/api/auth/me`, {
        headers: this.getHeaders()
      });
      if (!response.ok) throw new Error("Session invalid");
      return await response.json();
    } catch (error) {
      console.error("GetMe API error:", error);
      throw error;
    }
  },

  async getUsers() {
    const response = await authFetch(`${this.baseURL}/api/users`, { headers: this.getHeaders() });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  },


  // `keepDrafts`: the login ran out, the same person will sign in again
  logout({ keepDrafts = false } = {}) {
    photoLinks.clear();
    if (!keepDrafts) {
      forgetDrafts();
      this.forgetDevice();
    }
    localStorage.removeItem("token");
    localStorage.removeItem("user");
  },

  // No more notifications here after signing out. Headers are taken now, while there is a login.
  async forgetDevice() {
    const headers = this.getHeaders({ "Content-Type": "application/json" });
    try {
      const registration = await navigator.serviceWorker?.getRegistration();
      const subscription = await registration?.pushManager?.getSubscription();
      if (!subscription) return;
      await Promise.allSettled([subscription.unsubscribe(), this.unsubscribeFromPush(subscription.endpoint, headers)]);
    } catch { /* this browser has none */ }
  },

  async getPushKey() {
    const response = await authFetch(`${this.baseURL}/api/push/key`, { headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "The server cannot send notifications yet");
    return response.json();
  },

  async subscribeToPush(subscription) {
    const response = await authFetch(`${this.baseURL}/api/push/subscribe`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(subscription),
    });
    if (!response.ok) throw await problem(response, "Could not turn on the notifications");
  },

  async unsubscribeFromPush(endpoint, headers = this.getHeaders({ "Content-Type": "application/json" })) {
    await fetch(`${this.baseURL}/api/push/unsubscribe`, { method: "POST", headers, body: JSON.stringify({ endpoint }) });
  },

  getCurrentUser() {
    try {
      const userStr = localStorage.getItem("user");
      return userStr ? JSON.parse(userStr) : null;
    } catch (e) {
      return null;
    }
  },

  async getAllFound() {
    const response = await authFetch(`${this.baseURL}/all-found`, { headers: this.getHeaders() });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    rememberPhotoLinks(data.items);
    return data;
  },

  async reportFound(formData) {
    try {
      const response = await authFetch(`${this.baseURL}/report-found`, {
        method: "POST",
        headers: this.getHeaders(), // Appends authorization token
        body: formData, // Already FormData with file
      });
      if (!response.ok) throw await problem(response, `HTTP ${response.status}`);
      return await response.json();
    } catch (error) {
      console.error("Error reporting found item:", error);
      throw error;
    }
  },

  // A few found items at once, for staff. Gives a result for each.
  async reportFoundBatch(formData) {
    const response = await authFetch(`${this.baseURL}/api/items/batch-found`, { method: "POST", headers: this.getHeaders(), body: formData });
    if (!response.ok) throw await problem(response, `HTTP ${response.status}`);
    return response.json();
  },

  async reportLost(formData) {
    try {
      const response = await authFetch(`${this.baseURL}/report-lost`, {
        method: "POST",
        headers: this.getHeaders(),
        body: formData,
      });
      if (!response.ok) throw await problem(response, `HTTP ${response.status}`);
      return await response.json();
    } catch (error) {
      console.error("Error reporting lost item:", error);
      throw error;
    }
  },

  async searchLost(searchData) {
    try {
      const formData = new FormData();

      if (searchData.file) {
        formData.append("file", searchData.file);
      }
      if (searchData.text_query) {
        formData.append("text_query", searchData.text_query);
      }
      if (searchData.location) {
        formData.append("location", searchData.location);
      }
      if (searchData.category) {
        formData.append("category", searchData.category);
      }

      const response = await authFetch(`${this.baseURL}/search-lost`, {
        method: "POST",
        headers: this.getHeaders(),
        body: formData,
      });

      if (!response.ok) {
        throw await problem(response, `HTTP ${response.status}`);
      }
      const data = await response.json();
      rememberPhotoLinks(data.matches);
      return data;
    } catch (error) {
      console.error("Error searching lost items:", error);
      throw error;
    }
  },

  async raiseDispute(filename, reason = "") {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/dispute`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ reason }),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to raise dispute");
    }
    return await response.json();
  },

  async updateItemStatus(filename, status, claimedBy = null, claimedByName = null, pickupCode = null) {
    try {
      const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/status`, {
        method: "POST",
        headers: this.getHeaders({
          "Content-Type": "application/json"
        }),
        body: JSON.stringify({
          status,
          claimed_by: claimedBy,
          claimed_by_name: claimedByName,
          ...(pickupCode === null ? {} : { pickup_code: pickupCode })
        })
      });
      
      if (!response.ok) {
        throw await problem(response, "Failed to update status");
      }
      return await response.json();
    } catch (error) {
      console.error("Error updating status:", error);
      throw error;
    }
  },

  async setKeptAt(filename, keptAt) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/kept-at`, {
      method: "PUT",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ kept_at: keptAt }),
    });
    if (!response.ok) throw await problem(response, "Failed to save the place");
  },

  async receiveItem(filename) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/received`, { method: "POST", headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to mark the item as received");
  },

  async getItemHistory(filename) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/history`, { headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to load the history");
    return response.json();
  },

  async undoHandover(filename) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/undo-handover`, { method: "POST", headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to undo the handover");
    return response.json();
  },

  // What admins deleted in the last week, or null from a server that deletes for good
  async getDeletedItems() {
    const response = await authFetch(`${this.baseURL}/api/admin/deleted`, { headers: this.getHeaders() });
    if (!response.ok) return null;
    const { items } = await response.json();
    rememberPhotoLinks(items);
    return items;
  },

  async restoreItem(filename) {
    const response = await authFetch(`${this.baseURL}/api/admin/deleted/${encodeURIComponent(filename)}/restore`, { method: "POST", headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to restore the item");
  },

  async eraseDeletedItem(filename) {
    const response = await authFetch(`${this.baseURL}/api/admin/deleted/${encodeURIComponent(filename)}`, { method: "DELETE", headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to erase the item");
  },

  async deleteItems(filenames) {
    const response = await authFetch(`${this.baseURL}/api/items/delete`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ filenames }),
    });
    if (!response.ok) throw await problem(response, "Failed to delete the items");
    return response.json();
  },

  async moveItems(filenames, keptAt) {
    const response = await authFetch(`${this.baseURL}/api/items/move`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ filenames, kept_at: keptAt }),
    });
    if (!response.ok) throw await problem(response, "Failed to move the items");
    return response.json();
  },

  async deleteItem(filename) {
    try {
      const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}`, {
        method: "DELETE",
        headers: this.getHeaders()
      });
      
      if (!response.ok) {
        throw await problem(response, "Failed to delete item");
      }
      return await response.json();
    } catch (error) {
      console.error("Error deleting item:", error);
      throw error;
    }
  },

  async editReport(filename, details) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}`, {
      method: "PUT",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(details),
    });
    if (!response.ok) {
      const { detail } = await response.json().catch(() => ({}));
      throw new Error(typeof detail === "string" ? detail : "Could not save the changes");
    }
  },

  // The photo's address, or null when there is no photo this user can load.
  getPhotoUrl(filename) {
    return photoLinks.has(filename) ? `${this.baseURL}${photoLinks.get(filename)}` : null;
  },

  // The same photo in a size for cards and lists. An older server sends it in full size.
  getSmallPhotoUrl(filename) {
    const url = this.getPhotoUrl(filename);
    return url && !this.isBlurredCopy(url) ? `${url}&small=1` : url; // blurred copies are small already
  },

  // True when the server already sent a blurred copy, so the page must not blur it again.
  isBlurredCopy(url) {
    return Boolean(url) && url.includes("blurred=1");
  },

  getImageUrl(filename) {
    return this.getPhotoUrl(filename) || "/placeholder.svg";
  },

  getRegistryImageUrl(filename) {
    return this.getImageUrl(filename);
  },

  // --- Semester 3 Endpoints ---
  async getGoogleAuthConfig() {
    try {
      const response = await fetch(`${this.baseURL}/api/auth/google/config`);
      if (!response.ok) return { enabled: false, oauth_flow: false, client_id: "" };
      return await response.json();
    } catch {
      return { enabled: false, oauth_flow: false, client_id: "" };
    }
  },

  getGoogleAuthorizeUrl() {
    const fe = encodeURIComponent(window.location.origin);
    return `${this.baseURL}/api/auth/google/authorize?frontend_url=${fe}`;
  },

  async googleLogin(idToken) {
    const response = await fetch(`${this.baseURL}/api/auth/google`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id_token: idToken }),
    });
    if (!response.ok) {
      throw await problem(response, "Google sign-in failed");
    }
    const data = await response.json();
    if (data.token) {
      localStorage.setItem("token", data.token);
      localStorage.setItem("user", JSON.stringify(data.user));
    }
    return data;
  },

  autoTagImage(file, category) {
    return this.readItemPhoto(file, category);
  },

  // The same without the in-progress window, for reading photos while others are still being added
  async readItemPhoto(file, category = "") {
    const formData = new FormData();
    formData.append("file", file);
    if (category) formData.append("category", category);
    const response = await authFetch(`${this.baseURL}/api/vlm/auto-tag`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  },

  async startClaim(itemFilename) {
    const response = await authFetch(`${this.baseURL}/api/claims/start`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ item_filename: itemFilename }),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to start verification");
    }
    return this.withClearPhoto(await response.json());
  },

  async submitClaim(claimId, answers) {
    const response = await authFetch(`${this.baseURL}/api/claims/${claimId}/submit`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ answers }),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to submit claim answers");
    }
    return this.withClearPhoto(await response.json());
  },

  // The clear photo for someone who passed the check. Kept apart from the remembered links,
  // which the next refresh of the list replaces with blurred ones.
  withClearPhoto(data) {
    const [path] = Object.values(data.photo_links || {});
    return { ...data, clearPhoto: path ? `${this.baseURL}${path}` : null };
  },

  async confirmClaim(claimId, isMine) {
    const response = await authFetch(`${this.baseURL}/api/claims/${claimId}/confirm`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ is_mine: isMine }),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to save your answer");
    }
    return await response.json();
  },

  async getClaims() {
    const response = await authFetch(`${this.baseURL}/api/claims`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  },

  async getItemArchive() {
    const response = await authFetch(`${this.baseURL}/api/admin/archive`, { headers: this.getHeaders() });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  },

  async decideClaim(claimId, decision) {
    const response = await authFetch(`${this.baseURL}/api/claims/${claimId}/decide`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ decision }),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to record decision");
    }
    return await response.json();
  },

  async registerBelonging(formData) {
    const response = await authFetch(`${this.baseURL}/api/registry`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) {
      throw await problem(response, "Failed to register item");
    }
    const data = await response.json();
    rememberPhotoLinks([data]);
    return data;
  },

  async getRegistry() {
    const response = await authFetch(`${this.baseURL}/api/registry`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    rememberPhotoLinks(data.items);
    return data;
  },

  async deleteRegistryItem(qrToken) {
    const response = await authFetch(`${this.baseURL}/api/registry/${qrToken}`, {
      method: "DELETE",
      headers: this.getHeaders(),
    });
    if (!response.ok) throw await problem(response, "Failed to delete registry item");
    return await response.json();
  },

  getQrPngUrl(qrToken) {
    const origin = encodeURIComponent(window.location.origin);
    const link = photoLinks.get(`qr:${qrToken}`);
    return link ? `${this.baseURL}${link}&base_url=${origin}` : "/placeholder.svg";
  },

  // The same picture, for drawing it somewhere
  async getQrPicture(qrToken) {
    if (!photoLinks.has(`qr:${qrToken}`)) throw new Error("No link to this QR code");
    const response = await fetch(this.getQrPngUrl(qrToken), { cache: "no-store" });
    if (!response.ok) throw await problem(response, `HTTP ${response.status}`);
    return createImageBitmap(await response.blob());
  },

  async getQrPublicInfo(qrToken) {
    const response = await authFetch(`${this.baseURL}/api/qr/${encodeURIComponent(qrToken)}`, { headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "QR tag not found");
    const data = await response.json();
    rememberPhotoLinks([data]);
    return data;
  },

  async notifyQrOwner(qrToken, payload) {
    const response = await authFetch(`${this.baseURL}/api/qr/${encodeURIComponent(qrToken)}/notify`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw await problem(response, "Failed to send notification");
    return await response.json();
  },

  async getRegistryScans(qrToken) {
    const response = await authFetch(`${this.baseURL}/api/registry/${qrToken}/scans`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { scans: [] };
    return await response.json();
  },

  async staffRequest(method, path = "", body) {
    const response = await authFetch(`${this.baseURL}/api/staff${path}`, {
      method,
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: body && JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "That didn't work. Please try again.");
    return data;
  },
  getStaff() { return this.staffRequest("GET"); },
  addStaff(person) { return this.staffRequest("POST", "", person); },
  removeStaff(id) { return this.staffRequest("DELETE", `/${id}`); },

  async telegramLink(method) {
    const response = await authFetch(`${this.baseURL}/api/telegram/link`, { method, headers: this.getHeaders() });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "Could not reach the Telegram settings. Please try again.");
    return data;
  },
  getTelegramLink() { return this.telegramLink("GET"); },
  createTelegramLink() { return this.telegramLink("POST"); },
  removeTelegramLink() { return this.telegramLink("DELETE"); },

  // "Tell me when a wallet is found"
  async getWatches() {
    const response = await authFetch(`${this.baseURL}/api/watches`, { headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Please try again");
    return response.json();
  },

  async addWatch(watch) {
    const response = await authFetch(`${this.baseURL}/api/watches`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(watch),
    });
    if (!response.ok) throw await problem(response, "Please try again");
    return response.json();
  },

  async removeWatch(id) {
    const response = await authFetch(`${this.baseURL}/api/watches/${id}`, { method: "DELETE", headers: this.getHeaders() });
    if (!response.ok && response.status !== 404) throw await problem(response, "Please try again");
  },

  getNotificationStreamUrl() {
    const token = localStorage.getItem("token") || "";
    return `${this.baseURL}/api/notifications/stream?token=${encodeURIComponent(token)}`;
  },

  async getNotifications() {
    const response = await authFetch(`${this.baseURL}/api/notifications`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    return {
      ...data,
      notifications: (data.notifications || [])
        .filter((n) => !clearedAlerts.has(n.id))
        .map((n) => (readAlerts.has(n.id) ? { ...n, is_read: 1 } : n)),
    };
  },

  async markNotificationRead(notifId) {
    readAlerts.add(notifId);
    await authFetch(`${this.baseURL}/api/notifications/${notifId}/read`, {
      method: "POST",
      headers: this.getHeaders(),
    });
  },

  async dismissNotification(notifId) {
    clearedAlerts.add(notifId);
    try {
      const response = await authFetch(`${this.baseURL}/api/notifications/${notifId}`, {
        method: "DELETE",
        headers: this.getHeaders(),
      });
      if (!response.ok && response.status !== 404) throw new Error(`HTTP ${response.status}`);
    } catch (err) {
      clearedAlerts.delete(notifId);
      throw err;
    }
  },

  async clearNotifications(ids) {
    const response = await authFetch(`${this.baseURL}/api/notifications`, { method: "DELETE", headers: this.getHeaders() });
    if (response.status === 404 || response.status === 405) { // a server that can't clear them at once yet
      await Promise.all(ids.map((id) => this.dismissNotification(id)));
      return;
    }
    if (!response.ok) throw await problem(response, "Please try again");
    ids.forEach((id) => clearedAlerts.add(id));
  },

  async answerStillMissing(filename, stillMissing) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/still-missing`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ still_missing: stillMissing }),
    });
    if (!response.ok) throw await problem(response, "Please try again");
  },

  async thankFinder(filename, note) {
    const response = await authFetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/thanks`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ note }),
    });
    if (!response.ok) throw await problem(response, "Please try again");
  },

  async getAnalytics() {
    const response = await authFetch(`${this.baseURL}/api/analytics`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) throw await problem(response, "Failed to load analytics");
    return await response.json();
  },

  // { places: { id: { lost, found } }, elsewhere }
  async getReportsByPlace(days) {
    const response = await authFetch(`${this.baseURL}/api/analytics/places?days=${days}`, { headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to load the hotspots");
    return await response.json();
  },

  async getDeskHours() {
    const response = await authFetch(`${this.baseURL}/api/collection-hours`, { headers: this.getHeaders() });
    if (!response.ok) throw await problem(response, "Failed to load the opening hours");
    return (await response.json()).hours;
  },

  async setDeskHours(hours) {
    const response = await authFetch(`${this.baseURL}/api/collection-hours`, {
      method: "PUT", headers: this.getHeaders({ "Content-Type": "application/json" }), body: JSON.stringify(hours),
    });
    if (!response.ok) throw await problem(response, "Could not save the opening hours");
    return (await response.json()).hours;
  },

  async getChatThreads() {
    const response = await authFetch(`${this.baseURL}/api/chat/threads`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  },

  async getChatMessages(threadId) {
    const response = await authFetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}`, {
      headers: this.getHeaders(),
    });
    if (response.status === 403) return { messages: [], forbidden: true };
    if (!response.ok) throw new Error("Could not load the messages");
    const data = await response.json();
    rememberPhotoLinks(data.messages);
    return data;
  },

  getChatMediaUrl(filename) {
    return this.getImageUrl(filename);
  },

  async sendChatMessage(threadId, body, replyTo = null) {
    const response = await authFetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ body, reply_to: replyTo }),
    });
    if (!response.ok) throw await problem(response, "Failed to send message");
    return await response.json();
  },

  async markChatSeen(threadId, lastId) {
    await authFetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}/seen`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ last_id: lastId }),
    });
  },

  async sendChatMedia(threadId, file, caption = "", replyTo = null) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("body", caption);
    if (replyTo) formData.append("reply_to", replyTo);
    const response = await authFetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}/upload`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) throw await problem(response, "Failed to send image");
    return await response.json();
  },

  async editChatMessage(msgId, body) {
    const response = await authFetch(`${this.baseURL}/api/chat/messages/${msgId}`, {
      method: "PATCH",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ body }),
    });
    if (!response.ok) throw await problem(response, "Failed to edit message");
    return await response.json();
  },

  async deleteChatMessage(msgId) {
    const response = await authFetch(`${this.baseURL}/api/chat/messages/${msgId}`, {
      method: "DELETE",
      keepalive: true, // also when the page is being closed
      headers: this.getHeaders(),
    });
    if (!response.ok) throw await problem(response, "Failed to delete message");
    return await response.json();
  },

  // Deletes messages for oneself only; the others still see them
  async hideChatMessages(ids) {
    const response = await authFetch(`${this.baseURL}/api/chat/messages/hide`, {
      method: "POST",
      keepalive: true, // also when the page is being closed
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ ids }),
    });
    if (!response.ok) throw await problem(response, "Failed to remove messages");
    return await response.json();
  },

  async resetSiteData() {
    const response = await authFetch(`${this.baseURL}/api/admin/reset-data`, {
      method: "POST",
      headers: this.getHeaders(),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to reset site data");
    }
    return await response.json();
  },

  async translateTexts(texts, target = "hinglish") {
    const response = await authFetch(`${this.baseURL}/api/translate`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ texts, target }),
    });
    if (!response.ok) return { translations: texts };
    return await response.json();
  },

  async submitLostTip(formData) {
    const response = await authFetch(`${this.baseURL}/api/lost-tips`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) {
      throw await problem(response, "Failed to send tip");
    }
    return await response.json();
  },

  async getLostTips() {
    const response = await authFetch(`${this.baseURL}/api/lost-tips`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { tips: [] };
    const data = await response.json();
    rememberPhotoLinks(data.tips);
    return data;
  },

  async decideLostTip(tipId, decision) {
    const response = await authFetch(`${this.baseURL}/api/lost-tips/${tipId}/decide`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ decision }),
    });
    if (!response.ok) {
      throw await problem(response, "Failed to respond to tip");
    }
    return await response.json();
  },
};

// Searches, uploads and anything the AI reads show the "in progress" window until they are done.
Object.entries({
  searchLost: "search",
  reportFound: "report",
  reportLost: "report",
  autoTagImage: "readPhoto",
  startClaim: "questions",
  submitClaim: "answers",
  registerBelonging: "register",
  submitLostTip: "tip",
  sendChatMedia: "sendPhoto",
  deleteItem: "deleteItem",
  deleteItems: "deleteItems",
  eraseDeletedItem: "deleteItem",
  restoreItem: "restoreItem",
  moveItems: "moveItems",
  resetSiteData: "deleteAll",
}).forEach(([name, step]) => {
  const send = API[name];
  API[name] = (...details) => withProgress(step, () => send.apply(API, details));
});

export default API;
