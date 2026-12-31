// API Client for 404 Found Backend
// Configure the backend URL - adjust based on your deployment

// Signed links to original photos, keyed by filename. The server only sends them for photos this
// user may see; for anything else the plain URL is used and the server returns a blurred copy.
const photoLinks = new Map();

const rememberPhotoLinks = (records) => {
  (records || []).forEach((record) => {
    Object.entries(record?.photo_links || {}).forEach(([name, path]) => photoLinks.set(name, path));
  });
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
        const err = await response.json();
        throw new Error(err.detail || "Invalid credentials");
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

  async register(email, password, name, rollNumber = "N/A", role = "student") {
    try {
      const response = await fetch(`${this.baseURL}/api/auth/register`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ email, password, name, roll_number: rollNumber, role })
      });
      
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || "Registration failed");
      }
      
      const data = await response.json();
      if (data.token) {
        localStorage.setItem("token", data.token);
        localStorage.setItem("user", JSON.stringify(data.user));
      }
      return data;
    } catch (error) {
      console.error("Registration API error:", error);
      throw error;
    }
  },

  async getMe() {
    try {
      const response = await fetch(`${this.baseURL}/api/auth/me`, {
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
    try {
      const response = await fetch(`${this.baseURL}/api/users`, {
        headers: this.getHeaders()
      });
      if (!response.ok) throw new Error("Failed to fetch users");
      return await response.json();
    } catch (error) {
      console.error("Error fetching users:", error);
      return { users: [] };
    }
  },


  logout() {
    photoLinks.clear();
    localStorage.removeItem("token");
    localStorage.removeItem("user");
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
    try {
      const response = await fetch(`${this.baseURL}/all-found`, {
        headers: this.getHeaders()
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      rememberPhotoLinks(data.items);
      return data;
    } catch (error) {
      console.error("Error fetching found items:", error);
      return { items: [], total: 0 };
    }
  },

  async reportFound(formData) {
    try {
      const response = await fetch(`${this.baseURL}/report-found`, {
        method: "POST",
        headers: this.getHeaders(), // Appends authorization token
        body: formData, // Already FormData with file
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return await response.json();
    } catch (error) {
      console.error("Error reporting found item:", error);
      throw error;
    }
  },

  async reportLost(formData) {
    try {
      const response = await fetch(`${this.baseURL}/report-lost`, {
        method: "POST",
        headers: this.getHeaders(),
        body: formData,
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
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

      const response = await fetch(`${this.baseURL}/search-lost`, {
        method: "POST",
        headers: this.getHeaders(),
        body: formData,
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || `HTTP ${response.status}`);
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
    const response = await fetch(`${this.baseURL}/api/items/${encodeURIComponent(filename)}/dispute`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ reason }),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to raise dispute");
    }
    return await response.json();
  },

  async updateItemStatus(filename, status, claimedBy = null, claimedByName = null) {
    try {
      const response = await fetch(`${this.baseURL}/api/items/${filename}/status`, {
        method: "POST",
        headers: this.getHeaders({
          "Content-Type": "application/json"
        }),
        body: JSON.stringify({
          status,
          claimed_by: claimedBy,
          claimed_by_name: claimedByName
        })
      });
      
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || "Failed to update status");
      }
      return await response.json();
    } catch (error) {
      console.error("Error updating status:", error);
      throw error;
    }
  },

  async deleteItem(filename) {
    try {
      const response = await fetch(`${this.baseURL}/api/items/${filename}`, {
        method: "DELETE",
        headers: this.getHeaders()
      });
      
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || "Failed to delete item");
      }
      return await response.json();
    } catch (error) {
      console.error("Error deleting item:", error);
      throw error;
    }
  },

  // Helper to get image URL for found items
  getImageUrl(filename) {
    if (!filename || filename === "text_only" || filename.startsWith("text_")) {
      return "/placeholder.svg";
    }
    if (photoLinks.has(filename)) {
      return `${this.baseURL}${photoLinks.get(filename)}`;
    }
    if (/^(lost_|tg_lost_|tip_)/.test(filename)) {
      return `${this.baseURL}/lost_items/${filename}`;
    }
    return `${this.baseURL}/found_items/${filename}`;
  },

  getRegistryImageUrl(filename) {
    return `${this.baseURL}/registry_items/${filename}`;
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
      const err = await response.json();
      throw new Error(err.detail || "Google sign-in failed");
    }
    const data = await response.json();
    if (data.token) {
      localStorage.setItem("token", data.token);
      localStorage.setItem("user", JSON.stringify(data.user));
    }
    return data;
  },

  async autoTagImage(file, category = "") {
    const formData = new FormData();
    formData.append("file", file);
    if (category) formData.append("category", category);
    const response = await fetch(`${this.baseURL}/api/vlm/auto-tag`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  },

  async startClaim(itemFilename) {
    const response = await fetch(`${this.baseURL}/api/claims/start`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ item_filename: itemFilename }),
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Failed to start verification");
    }
    return await response.json();
  },

  async submitClaim(claimId, answers) {
    const response = await fetch(`${this.baseURL}/api/claims/${claimId}/submit`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ answers }),
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Failed to submit claim answers");
    }
    const data = await response.json();
    rememberPhotoLinks([data]);
    return data;
  },

  async getClaims() {
    const response = await fetch(`${this.baseURL}/api/claims`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { claims: [] };
    return await response.json();
  },

  async decideClaim(claimId, decision) {
    const response = await fetch(`${this.baseURL}/api/claims/${claimId}/decide`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ decision }),
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Failed to record decision");
    }
    return await response.json();
  },

  async registerBelonging(formData) {
    const response = await fetch(`${this.baseURL}/api/registry`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Failed to register item");
    }
    return await response.json();
  },

  async getRegistry() {
    const response = await fetch(`${this.baseURL}/api/registry`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { items: [] };
    return await response.json();
  },

  async deleteRegistryItem(qrToken) {
    const response = await fetch(`${this.baseURL}/api/registry/${qrToken}`, {
      method: "DELETE",
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error("Failed to delete registry item");
    return await response.json();
  },

  getQrPngUrl(qrToken) {
    const origin = encodeURIComponent(window.location.origin);
    return `${this.baseURL}/api/registry/${qrToken}/qr.png?base_url=${origin}`;
  },

  async getQrPublicInfo(qrToken) {
    const response = await fetch(`${this.baseURL}/api/qr/${qrToken}`);
    if (!response.ok) throw new Error("QR tag not found");
    return await response.json();
  },

  async notifyQrOwner(qrToken, payload) {
    const response = await fetch(`${this.baseURL}/api/qr/${qrToken}/notify`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error("Failed to send notification");
    return await response.json();
  },

  async getRegistryScans(qrToken) {
    const response = await fetch(`${this.baseURL}/api/registry/${qrToken}/scans`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { scans: [] };
    return await response.json();
  },

  getNotificationStreamUrl() {
    const token = localStorage.getItem("token") || "";
    return `${this.baseURL}/api/notifications/stream?token=${encodeURIComponent(token)}`;
  },

  async getNotifications() {
    const response = await fetch(`${this.baseURL}/api/notifications`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { notifications: [] };
    return await response.json();
  },

  async markNotificationRead(notifId) {
    await fetch(`${this.baseURL}/api/notifications/${notifId}/read`, {
      method: "POST",
      headers: this.getHeaders(),
    });
  },

  async getAnalytics() {
    const response = await fetch(`${this.baseURL}/api/analytics`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error("Failed to load analytics");
    return await response.json();
  },

  async getChatThreads() {
    const response = await fetch(`${this.baseURL}/api/chat/threads`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { threads: [] };
    return await response.json();
  },

  async getChatMessages(threadId) {
    const response = await fetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}`, {
      headers: this.getHeaders(),
    });
    if (response.status === 403) return { messages: [], forbidden: true };
    if (!response.ok) return { messages: [] };
    return await response.json();
  },

  getChatMediaUrl(filename) {
    return `${this.baseURL}/chat_media/${encodeURIComponent(filename)}`;
  },

  async sendChatMessage(threadId, body) {
    const response = await fetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ body }),
    });
    if (!response.ok) throw new Error("Failed to send message");
    return await response.json();
  },

  async sendChatMedia(threadId, file, caption = "") {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("body", caption);
    const response = await fetch(`${this.baseURL}/api/chat/threads/${encodeURIComponent(threadId)}/upload`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) throw new Error("Failed to send image");
    return await response.json();
  },

  async editChatMessage(msgId, body) {
    const response = await fetch(`${this.baseURL}/api/chat/messages/${msgId}`, {
      method: "PATCH",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ body }),
    });
    if (!response.ok) throw new Error("Failed to edit message");
    return await response.json();
  },

  async deleteChatMessage(msgId) {
    const response = await fetch(`${this.baseURL}/api/chat/messages/${msgId}`, {
      method: "DELETE",
      headers: this.getHeaders(),
    });
    if (!response.ok) throw new Error("Failed to delete message");
    return await response.json();
  },

  async resetSiteData() {
    const response = await fetch(`${this.baseURL}/api/admin/reset-data`, {
      method: "POST",
      headers: this.getHeaders(),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to reset site data");
    }
    return await response.json();
  },

  async translateTexts(texts, target = "hinglish") {
    const response = await fetch(`${this.baseURL}/api/translate`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ texts, target }),
    });
    if (!response.ok) return { translations: texts };
    return await response.json();
  },

  async submitLostTip(formData) {
    const response = await fetch(`${this.baseURL}/api/lost-tips`, {
      method: "POST",
      headers: this.getHeaders(),
      body: formData,
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to send tip");
    }
    return await response.json();
  },

  async getLostTips() {
    const response = await fetch(`${this.baseURL}/api/lost-tips`, {
      headers: this.getHeaders(),
    });
    if (!response.ok) return { tips: [] };
    const data = await response.json();
    rememberPhotoLinks(data.tips);
    return data;
  },

  async decideLostTip(tipId, decision) {
    const response = await fetch(`${this.baseURL}/api/lost-tips/${tipId}/decide`, {
      method: "POST",
      headers: this.getHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ decision }),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to respond to tip");
    }
    return await response.json();
  },
};

export default API;
