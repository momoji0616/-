import { systemTabs } from '../lib/config'

function SystemLayout({
  user,
  activeTab,
  systemMessage,
  onTabChange,
  onLogout,
  children,
}) {
  return (
    <main className="system-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">临床辅助决策系统</p>
          <h1>融合多模态数据分析的肺结节疾病辅助诊疗系统</h1>
        </div>
        <div className="topbar-actions">
          <div className="user-card">
            <strong>{user?.full_name ?? user?.username}</strong>
            <span>{user?.role}</span>
          </div>
          <button className="secondary-button" onClick={onLogout}>
            退出登录
          </button>
        </div>
      </header>

      <nav className="tabs">
        {systemTabs.map(([key, label]) => (
          <button key={key} className={activeTab === key ? 'active' : ''} onClick={() => onTabChange(key)}>
            {label}
          </button>
        ))}
      </nav>

      {systemMessage ? <p className="notice">{systemMessage}</p> : null}
      {children}
    </main>
  )
}

export default SystemLayout
