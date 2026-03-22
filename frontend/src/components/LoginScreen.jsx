function LoginScreen({
  authMode,
  authForm,
  authError,
  busy,
  onAuthModeChange,
  onAuthFormChange,
  onSubmit,
}) {
  return (
    <main className="auth-shell">
      <section className="auth-card">
        <div className="auth-copy">
          <p className="eyebrow">肺部结节诊疗辅助平台</p>
          <h1>融合多模态数据分析的肺结节疾病辅助诊疗系统</h1>
          <p>集成结构化指标预测、CT 影像识别、数据可视化与在线问诊功能，辅助临床诊断决策。</p>
        </div>

        <form className="auth-form" onSubmit={onSubmit}>
          <div className="segmented">
            <button type="button" className={authMode === 'login' ? 'active' : ''} onClick={() => onAuthModeChange('login')}>
              登录
            </button>
            <button type="button" className={authMode === 'register' ? 'active' : ''} onClick={() => onAuthModeChange('register')}>
              注册
            </button>
          </div>

          <label>
            <span>用户名</span>
            <input value={authForm.username} onChange={(event) => onAuthFormChange('username', event.target.value)} />
          </label>

          {authMode === 'register' ? (
            <label>
              <span>姓名</span>
              <input value={authForm.full_name} onChange={(event) => onAuthFormChange('full_name', event.target.value)} />
            </label>
          ) : null}

          <label>
            <span>密码</span>
            <input type="password" value={authForm.password} onChange={(event) => onAuthFormChange('password', event.target.value)} />
          </label>

          <button className="primary-button" type="submit" disabled={busy}>
            {busy ? '提交中...' : authMode === 'login' ? '进入系统' : '创建账号'}
          </button>
          {authError ? <p className="error-text">{authError}</p> : null}
        </form>
      </section>
    </main>
  )
}

export default LoginScreen
