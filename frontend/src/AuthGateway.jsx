import { useCallback, useEffect, useMemo, useState } from 'react'
import App from './App.jsx'

const USERS_STORAGE_KEY = 'crowd_users_v1'
const BOOKINGS_STORAGE_KEY = 'crowd_booking_requests_v1'
const SESSION_STORAGE_KEY = 'crowd_session_v1'

const ADMIN_EMAIL = 'admin@crowd.local'
const ADMIN_PASSWORD = 'admin123'
const DEFAULT_USERS = [
  {
    name: 'Demo User',
    email: 'user@crowd.local',
    password: 'user123',
  },
]

function readJsonStorage(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key)
    if (!raw) return fallback
    const parsed = JSON.parse(raw)
    return parsed ?? fallback
  } catch {
    return fallback
  }
}

function writeJsonStorage(key, value) {
  window.localStorage.setItem(key, JSON.stringify(value))
}

function cleanEmail(value) {
  return String(value || '').trim().toLowerCase()
}

function normalizeUsers(rawUsers) {
  if (!Array.isArray(rawUsers)) return []
  return rawUsers
    .map((item) => ({
      name: String(item?.name || '').trim(),
      email: cleanEmail(item?.email),
      password: String(item?.password || ''),
    }))
    .filter((item) => item.name && item.email && item.password)
}

function formatTimestamp(ts) {
  if (!ts) return '--'
  const date = new Date(ts)
  if (Number.isNaN(date.getTime())) return '--'
  return date.toLocaleString()
}

function isAuthView(view) {
  return view === 'welcome' || view === 'user-login' || view === 'admin-login'
}

function parseViewFromHash(hash) {
  const value = String(hash || '').replace(/^#/, '').trim()
  if (
    value === 'welcome' ||
    value === 'user-login' ||
    value === 'admin-login' ||
    value === 'user-dashboard' ||
    value === 'admin-requests' ||
    value === 'admin-dashboard'
  ) {
    return value
  }
  return 'welcome'
}

function setBrowserHash(view, { replace = false } = {}) {
  const nextHash = `#${view}`
  const nextUrl = `${window.location.pathname}${window.location.search}${nextHash}`
  if (replace) {
    window.history.replaceState(null, '', nextUrl)
    return
  }
  if (window.location.hash !== nextHash) {
    window.location.hash = nextHash
  }
}

function AuthGateway() {
  const [activeView, setActiveView] = useState(() => {
    const initialView = parseViewFromHash(window.location.hash)
    return isAuthView(initialView) ? initialView : 'welcome'
  })
  const [adminTab, setAdminTab] = useState('requests')
  const [users] = useState(() => {
    const storedUsers = normalizeUsers(readJsonStorage(USERS_STORAGE_KEY, []))
    if (storedUsers.length > 0) {
      return storedUsers
    }
    writeJsonStorage(USERS_STORAGE_KEY, DEFAULT_USERS)
    return DEFAULT_USERS
  })
  const [requests, setRequests] = useState(() => readJsonStorage(BOOKINGS_STORAGE_KEY, []))
  const [session, setSession] = useState(() => readJsonStorage(SESSION_STORAGE_KEY, null))
  const [errorMessage, setErrorMessage] = useState('')

  const [userLoginForm, setUserLoginForm] = useState({
    email: '',
    password: '',
  })

  const [adminLoginForm, setAdminLoginForm] = useState({
    email: '',
    password: '',
  })

  const [bookingForm, setBookingForm] = useState({
    landName: '',
    slotDate: '',
    slotTime: '',
    notes: '',
  })

  const visibleRequests = useMemo(() => {
    if (!session || session.role !== 'user') return []
    return requests.filter((item) => item.userEmail === session.email)
  }, [requests, session])

  const pendingCount = useMemo(
    () => requests.filter((item) => item.status === 'PENDING').length,
    [requests],
  )

  const uniqueUsersCount = useMemo(() => {
    const unique = new Set(requests.map((item) => item.userEmail))
    return unique.size
  }, [requests])

  const clearSession = useCallback(() => {
    setSession(null)
    window.localStorage.removeItem(SESSION_STORAGE_KEY)
  }, [])

  const goToAuthView = useCallback((nextView = 'welcome', options = {}) => {
    const targetView = isAuthView(nextView) ? nextView : 'welcome'
    const { replace = false, clearCurrentSession = false } = options

    if (clearCurrentSession) {
      clearSession()
    }

    setActiveView(targetView)
    setErrorMessage('')
    setBrowserHash(targetView, { replace })
  }, [clearSession])

  const goToAdminTab = (nextTab, options = {}) => {
    const normalizedTab = nextTab === 'dashboard' ? 'dashboard' : 'requests'
    const { replace = false } = options
    setAdminTab(normalizedTab)
    setBrowserHash(normalizedTab === 'dashboard' ? 'admin-dashboard' : 'admin-requests', { replace })
  }

  useEffect(() => {
    if (!window.location.hash) {
      setBrowserHash('welcome', { replace: true })
    }

    const onHashChange = () => {
      const view = parseViewFromHash(window.location.hash)

      if (view === 'user-dashboard') {
        if (session?.role === 'user') return
        goToAuthView('user-login', { replace: true })
        return
      }

      if (view === 'admin-requests' || view === 'admin-dashboard') {
        if (session?.role === 'admin') {
          setAdminTab(view === 'admin-dashboard' ? 'dashboard' : 'requests')
          return
        }
        goToAuthView('admin-login', { replace: true })
        return
      }

      if (isAuthView(view)) {
        if (session) {
          clearSession()
        }
        setActiveView(view)
        setErrorMessage('')
      }
    }

    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [clearSession, goToAuthView, session])

  const startUserSession = (user) => {
    const userSession = {
      role: 'user',
      email: user.email,
      name: user.name,
      createdAt: new Date().toISOString(),
    }
    setSession(userSession)
    writeJsonStorage(SESSION_STORAGE_KEY, userSession)
    setErrorMessage('')
    setBrowserHash('user-dashboard')
  }

  const startAdminSession = () => {
    const adminSession = {
      role: 'admin',
      email: ADMIN_EMAIL,
      name: 'Admin',
      createdAt: new Date().toISOString(),
    }
    setSession(adminSession)
    setAdminTab('requests')
    writeJsonStorage(SESSION_STORAGE_KEY, adminSession)
    setErrorMessage('')
    setBrowserHash('admin-requests')
  }

  const logout = (nextView = 'welcome') => {
    goToAuthView(nextView, { clearCurrentSession: true })
  }

  const onUserLoginSubmit = (event) => {
    event.preventDefault()
    const email = cleanEmail(userLoginForm.email)
    const password = userLoginForm.password

    const user = users.find((item) => item.email === email && item.password === password)
    if (!user) {
      setErrorMessage('Invalid user email or password.')
      return
    }

    setUserLoginForm({ email: '', password: '' })
    startUserSession(user)
  }

  const onAdminLoginSubmit = (event) => {
    event.preventDefault()
    const email = cleanEmail(adminLoginForm.email)
    const password = adminLoginForm.password

    if (email !== ADMIN_EMAIL || password !== ADMIN_PASSWORD) {
      setErrorMessage('Invalid admin credentials.')
      return
    }

    setAdminLoginForm({ email: '', password: '' })
    startAdminSession()
  }

  const onBookingSubmit = (event) => {
    event.preventDefault()

    if (!session || session.role !== 'user') return

    const landName = bookingForm.landName.trim()
    const notes = bookingForm.notes.trim()

    if (!landName || !bookingForm.slotDate || !bookingForm.slotTime) {
      setErrorMessage('Please fill land name, slot date and slot time.')
      return
    }

    const newRequest = {
      id: `r-${Date.now()}`,
      landName,
      slotDate: bookingForm.slotDate,
      slotTime: bookingForm.slotTime,
      notes,
      userEmail: session.email,
      userName: session.name,
      status: 'PENDING',
      createdAt: new Date().toISOString(),
    }

    const updatedRequests = [newRequest, ...requests]
    setRequests(updatedRequests)
    writeJsonStorage(BOOKINGS_STORAGE_KEY, updatedRequests)
    setBookingForm({ landName: '', slotDate: '', slotTime: '', notes: '' })
    setErrorMessage('')
  }

  const updateRequestStatus = (requestId, nextStatus) => {
    const updatedRequests = requests.map((item) =>
      item.id === requestId ? { ...item, status: nextStatus } : item,
    )
    setRequests(updatedRequests)
    writeJsonStorage(BOOKINGS_STORAGE_KEY, updatedRequests)
  }

  if (session?.role === 'admin') {
    return (
      <main className="entry-user-shell">
        <div className="entry-panel admin-panel">
          <header className="entry-header">
            <div>
              <h1>Admin Request Dashboard</h1>
              <p>Review user land-slot booking requests and manage their status.</p>
            </div>
            <button className="entry-btn secondary" type="button" onClick={logout}>
              Logout
            </button>
          </header>

          <div className="admin-workspace">
            <nav className="admin-nav" aria-label="Admin sections">
              <button
                type="button"
                className={`admin-nav-btn ${adminTab === 'requests' ? 'active' : ''}`}
                onClick={() => goToAdminTab('requests')}
              >
                User Requests
              </button>
              <button
                type="button"
                className={`admin-nav-btn ${adminTab === 'dashboard' ? 'active' : ''}`}
                onClick={() => goToAdminTab('dashboard')}
              >
                Dashboard Analysis
              </button>
            </nav>

            <section className="admin-content">
              {adminTab === 'requests' ? (
                <>
                  <section className="admin-kpis">
                    <article>
                      <span>Total Requests</span>
                      <strong>{requests.length}</strong>
                    </article>
                    <article>
                      <span>Pending Requests</span>
                      <strong>{pendingCount}</strong>
                    </article>
                    <article>
                      <span>Users Requested</span>
                      <strong>{uniqueUsersCount}</strong>
                    </article>
                  </section>

                  <div className="table-scroll">
                    <table className="entry-table">
                      <thead>
                        <tr>
                          <th>User</th>
                          <th>Email</th>
                          <th>Land</th>
                          <th>Date</th>
                          <th>Time</th>
                          <th>Status</th>
                          <th>Requested At</th>
                          <th>Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {requests.length === 0 ? (
                          <tr>
                            <td colSpan={8}>No booking requests yet.</td>
                          </tr>
                        ) : (
                          requests.map((item) => (
                            <tr key={item.id}>
                              <td>{item.userName}</td>
                              <td>{item.userEmail}</td>
                              <td>{item.landName}</td>
                              <td>{item.slotDate}</td>
                              <td>{item.slotTime}</td>
                              <td>
                                <span className={`status-pill ${item.status.toLowerCase()}`}>{item.status}</span>
                              </td>
                              <td>{formatTimestamp(item.createdAt)}</td>
                              <td className="action-row">
                                <button
                                  type="button"
                                  className="entry-btn tiny"
                                  onClick={() => updateRequestStatus(item.id, 'APPROVED')}
                                >
                                  Approve
                                </button>
                                <button
                                  type="button"
                                  onClick={() => updateRequestStatus(item.id, 'REJECTED')}
                                >
                                  Reject
                                </button>
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div className="admin-dashboard-embed">
                  <App />
                </div>
              )}
            </section>
          </div>
        </div>
      </main>
    )
  }

  if (session?.role === 'user') {
    return (
      <main className="entry-user-shell">
        <section className="entry-panel user-panel">
          <header className="entry-header">
            <div>
              <h1>Welcome, {session.name}</h1>
              <p>Request your land slot below, then access the crowd management dashboard.</p>
            </div>
            <div className="entry-header-actions">
              <button className="entry-btn ghost" type="button" onClick={() => logout('admin-login')}>
                Admin Login
              </button>
              <button className="entry-btn secondary" type="button" onClick={() => logout('welcome')}>
                Logout
              </button>
            </div>
          </header>

          {errorMessage ? <p className="entry-error">{errorMessage}</p> : null}

          <form className="entry-form" onSubmit={onBookingSubmit}>
            <label>
              Land / Slot Name
              <input
                type="text"
                value={bookingForm.landName}
                onChange={(event) => setBookingForm((prev) => ({ ...prev, landName: event.target.value }))}
                placeholder="Example: East Ground - Slot A"
                required
              />
            </label>

            <label>
              Date
              <input
                type="date"
                value={bookingForm.slotDate}
                onChange={(event) => setBookingForm((prev) => ({ ...prev, slotDate: event.target.value }))}
                required
              />
            </label>

            <label>
              Time
              <input
                type="time"
                value={bookingForm.slotTime}
                onChange={(event) => setBookingForm((prev) => ({ ...prev, slotTime: event.target.value }))}
                required
              />
            </label>

            <label className="full-width">
              Notes
              <textarea
                value={bookingForm.notes}
                onChange={(event) => setBookingForm((prev) => ({ ...prev, notes: event.target.value }))}
                rows={3}
                placeholder="Optional booking details"
              />
            </label>

            <button className="entry-btn" type="submit">
              Submit Booking Request
            </button>
          </form>

          <div className="table-scroll">
            <table className="entry-table">
              <thead>
                <tr>
                  <th>Land</th>
                  <th>Date</th>
                  <th>Time</th>
                  <th>Status</th>
                  <th>Requested At</th>
                </tr>
              </thead>
              <tbody>
                {visibleRequests.length === 0 ? (
                  <tr>
                    <td colSpan={5}>No requests submitted yet.</td>
                  </tr>
                ) : (
                  visibleRequests.map((item) => (
                    <tr key={item.id}>
                      <td>{item.landName}</td>
                      <td>{item.slotDate}</td>
                      <td>{item.slotTime}</td>
                      <td>
                        <span className={`status-pill ${item.status.toLowerCase()}`}>{item.status}</span>
                      </td>
                      <td>{formatTimestamp(item.createdAt)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>

        <App />
      </main>
    )
  }

  return (
    <main className="entry-shell">
      <section className={`entry-panel ${activeView === 'welcome' ? 'welcome-panel' : ''}`}>
        {activeView === 'welcome' ? (
          <div className="welcome-layout">
            <header className="welcome-topbar" aria-label="Crowd control branding">
              <div className="welcome-brand">CrowdControl</div>
            </header>

            <div className="welcome-intro">
              <p>Select your account type to manage your crowd systems.</p>
            </div>

            <div className="welcome-main">
              <div className="welcome-cards" role="group" aria-label="Login options">
                <button
                  className="access-card-light"
                  type="button"
                  onClick={() => goToAuthView('user-login')}
                >
                  <span className="access-card-icon access-card-icon-user" aria-hidden="true">
                    ⟡
                  </span>
                  <span className="access-card-copy">
                    <strong>User Login</strong>
                    <small>Standard dashboard access</small>
                  </span>
                </button>

                <button
                  className="access-card-light"
                  type="button"
                  onClick={() => goToAuthView('admin-login')}
                >
                  <span className="access-card-icon access-card-icon-admin" aria-hidden="true">
                    ⦿
                  </span>
                  <span className="access-card-copy">
                    <strong>Admin Login</strong>
                    <small>System-wide configuration</small>
                  </span>
                </button>

                <div className="welcome-links">
                  <button type="button" className="welcome-link-button">Forgot your password?</button>
                  <button type="button" className="welcome-link-button accent" onClick={() => goToAuthView('user-login')}>
                    New here? Request Access
                  </button>
                </div>
              </div>

              <div className="welcome-art" aria-hidden="true">
                <span className="welcome-art-cluster cluster-a" />
                <span className="welcome-art-cluster cluster-b" />
                <span className="welcome-art-cluster cluster-c" />
                <span className="welcome-art-cluster cluster-d" />
              </div>
            </div>

            <footer className="welcome-footer">
              <span>© 2024 Crowd Management Systems. All rights reserved.</span>
              <nav>
                <a href="#">Privacy Policy</a>
                <a href="#">Terms of Service</a>
                <a href="#">Help Center</a>
              </nav>
            </footer>
          </div>
        ) : activeView === 'admin-login' ? (
          <>
            <div className="admin-login-topbar">
              <strong>CrowdGuard Admin</strong>
            </div>

            <header className="admin-login-hero">
              <h1>Crowd Management Access</h1>
              <p>Select login type to continue to your dashboard.</p>
            </header>
          </>
        ) : (
          <header className="entry-header">
            <div>
              <h1>Crowd Management Access</h1>
              <p>Select login type to continue to your dashboard.</p>
            </div>
          </header>
        )}

        {errorMessage ? <p className="entry-error">{errorMessage}</p> : null}

        {activeView === 'user-login' ? (
          <form className="user-login-form" onSubmit={onUserLoginSubmit}>
            <h2>User Login</h2>

            <label className="login-field">
              <span className="login-field-label">Email ID</span>
              <span className="login-input-wrap">
                <span className="login-icon" aria-hidden="true">
                  ✉
                </span>
                <input
                  type="email"
                  placeholder="Enter your email"
                  value={userLoginForm.email}
                  onChange={(event) => setUserLoginForm((prev) => ({ ...prev, email: event.target.value }))}
                  required
                />
              </span>
            </label>

            <label className="login-field">
              <span className="login-field-head">
                <span className="login-field-label">Password</span>
                <button className="login-forgot" type="button">
                  Forgot?
                </button>
              </span>
              <span className="login-input-wrap">
                <span className="login-icon" aria-hidden="true">
                  ⬒
                </span>
                <input
                  type="password"
                  placeholder="Enter your password"
                  value={userLoginForm.password}
                  onChange={(event) =>
                    setUserLoginForm((prev) => ({ ...prev, password: event.target.value }))
                  }
                  required
                />
                <span className="login-eye" aria-hidden="true">
                  ◉
                </span>
              </span>
            </label>

            <button className="entry-btn login-submit" type="submit">
              Login ↪
            </button>

            <p className="admin-login-note">Default user credentials: user@crowd.local / user123</p>

            <button
              className="login-signup-link"
              type="button"
              onClick={() => {
                logout('admin-login')
              }}
            >
              Go to Admin Login
            </button>
          </form>
        ) : null}

        {activeView === 'admin-login' ? (
          <form className="admin-login-form" onSubmit={onAdminLoginSubmit}>
            <h2>
              <span className="admin-login-title-bar" aria-hidden="true" />
              Admin Login
            </h2>

            <label className="admin-login-field">
              <span>Admin Email ID</span>
              <div className="admin-login-input-wrap">
                <input
                  type="email"
                  placeholder="name@crowd.local"
                  value={adminLoginForm.email}
                  onChange={(event) => setAdminLoginForm((prev) => ({ ...prev, email: event.target.value }))}
                  required
                />
                <i aria-hidden="true">@</i>
              </div>
            </label>

            <label className="admin-login-field">
              <span>Password</span>
              <div className="admin-login-input-wrap">
                <input
                  type="password"
                  placeholder="........"
                  value={adminLoginForm.password}
                  onChange={(event) =>
                    setAdminLoginForm((prev) => ({ ...prev, password: event.target.value }))
                  }
                  required
                />
                <i aria-hidden="true">◼</i>
              </div>
            </label>

            <button className="entry-btn admin-login-submit" type="submit">
              Login as Admin →
            </button>
            <button className="entry-btn admin-login-back" type="button" onClick={() => goToAuthView('welcome')}>
              ← Back
            </button>

            <p className="admin-login-note">Default admin credentials: {ADMIN_EMAIL} / {ADMIN_PASSWORD}</p>
          </form>
        ) : null}
      </section>
    </main>
  )
}

export default AuthGateway
