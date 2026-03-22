const TOKEN_KEY = 'lung-system-token'
const USER_KEY = 'lung-system-user'

export function loadStoredToken() {
  return localStorage.getItem(TOKEN_KEY) ?? ''
}

export function loadStoredUser() {
  const saved = localStorage.getItem(USER_KEY)
  return saved ? JSON.parse(saved) : null
}

export function persistAuth(token, user) {
  localStorage.setItem(TOKEN_KEY, token)
  localStorage.setItem(USER_KEY, JSON.stringify(user))
}

export function clearStoredAuth() {
  localStorage.removeItem(TOKEN_KEY)
  localStorage.removeItem(USER_KEY)
}
