/* Session helper backed by the FastAPI server.
   - The signed-in user is injected by the server as window.__ME__ (so Auth.me() is synchronous).
   - The session itself lives in an HTTP-only cookie; no token is ever stored in localStorage. */
const Auth = (() => {
  const me = window.__ME__ || null;
  const HEADERS = { "Content-Type": "application/json", "X-Requested-With": "fetch" };

  async function call(method, url, body) {
    let res;
    try {
      res = await fetch(url, {
        method,
        headers: HEADERS,
        credentials: "same-origin",
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) {
      throw "Can't reach the server. Check your connection.";
    }
    let data = null;
    try { data = await res.json(); } catch (e) {}
    if (!res.ok) {
      if (res.status === 401 && me) { location.replace("/auth/login"); }
      throw (data && typeof data.detail === "string" && data.detail) || "Something went wrong. Try again.";
    }
    return data || {};
  }

  return {
    me: () => me,
    call,
    home: () => (me ? "/" + me.role + "/dashboard" : "/auth/login"),
    // Each resolves to the URL the user should be sent to next.
    async register(name, email, password, role="student", admin_key=null) {
      const payload = { full_name: name, email, password, role };
      if (admin_key) payload.admin_key = admin_key;
      const d = await call("POST", "/auth/api/signup", payload);
      return d.redirect_url;
    },
    async login(email, password, expected_role=null) {
      const payload = { email, password };
      if (expected_role) payload.expected_role = expected_role;
      const d = await call("POST", "/auth/api/login", payload);
      return d.redirect_url;
    },
    update: (fields) => call("PATCH", "/auth/api/me", fields),
    async logout() {
      try { await call("POST", "/auth/logout"); } catch (e) {}
      location.replace("/");
    },
  };
})();
