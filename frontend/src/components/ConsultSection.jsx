function ConsultSection({
  consultQuestion,
  consultResult,
  consultHistory,
  currentSessionMessages,
  busy,
  onQuestionChange,
  onSubmit,
  onNewSession,
  currentSessionId,
}) {
  return (
    <section className="grid consult-grid">
      <form className="panel form-panel" onSubmit={onSubmit}>
        <div className="panel-head">
          <h2>在线问诊 / 医学科普</h2>
          <button type="button" className="secondary-button" onClick={onNewSession}>
            新建对话
          </button>
        </div>
        {currentSessionId && (
          <p className="muted">当前会话：{currentSessionId.slice(0, 8)}... （支持多轮对话）</p>
        )}

        {/* 显示当前会话的所有消息 */}
        {currentSessionMessages.length > 0 && (
          <div className="feed" style={{ marginBottom: '16px', maxHeight: '400px', overflowY: 'auto' }}>
            {currentSessionMessages.map((msg, index) => (
              <div key={index} className="feed-item">
                <p><strong>问：</strong>{msg.question}</p>
                <small><strong>答：</strong>{msg.answer}</small>
              </div>
            ))}
          </div>
        )}

        <textarea
          value={consultQuestion}
          onChange={(event) => onQuestionChange(event.target.value)}
          rows={6}
          placeholder="继续提问..."
        />
        <button className="primary-button" type="submit" disabled={busy}>
          {busy ? '生成中...' : '提交问题'}
        </button>
        {consultResult && currentSessionMessages.length === 0 ? (
          <div className="answer-box">
            {consultResult.knowledge_used > 0 && (
              <small className="muted">参考 {consultResult.knowledge_used} 条医学知识</small>
            )}
            {consultResult.context_messages > 0 && (
              <small className="muted"> · {consultResult.context_messages / 2} 轮上下文</small>
            )}
            <p>{consultResult.answer}</p>
          </div>
        ) : null}
      </form>

      <article className="panel result-panel">
        <h2>历史问诊</h2>
        <p className="muted">其他会话的历史记录</p>
        <div className="feed">
          {consultHistory.length ? (
            consultHistory
              .filter((item) => !currentSessionId || item.session_id !== currentSessionId)
              .map((item) => (
                <div key={item.id} className="feed-item">
                  <p>{item.question}</p>
                  <small className="muted">{item.answer}</small>
                </div>
              ))
          ) : (
            <p className="muted">暂无问诊记录</p>
          )}
        </div>
      </article>
    </section>
  )
}

export default ConsultSection
