function MedicalTextSection({
  medicalText,
  medicalTextResult,
  busy,
  onTextChange,
  onSubmit,
}) {
  return (
    <section className="grid feature-grid">
      <form className="panel form-panel" onSubmit={onSubmit}>
        <div className="panel-head">
          <h2>病历文本分析</h2>
          <p className="muted">词向量 + LSTM + 注意力机制</p>
        </div>
        <textarea
          value={medicalText}
          onChange={(event) => onTextChange(event.target.value)}
          rows={12}
          placeholder="请输入患者病历文本，包括症状描述、既往病史、家族史等信息..."
        />
        <button className="primary-button" type="submit" disabled={busy}>
          {busy ? '分析中...' : '执行文本分析'}
        </button>
      </form>

      <article className="panel result-panel">
        <h2>文本分析结果</h2>
        {medicalTextResult ? (
          <>
            <p className="result-title">{medicalTextResult.label}</p>
            <p className="result-score">风险概率 {(medicalTextResult.probability * 100).toFixed(1)}%</p>
            {medicalTextResult.attention_weights && (
              <>
                <h3>关键特征权重</h3>
                <div className="feed">
                  {medicalTextResult.attention_weights.slice(0, 8).map((item, index) => (
                    <div key={index} className="feed-item">
                      <strong>{item.token}</strong>
                      <p>注意力权重：{(item.weight * 100).toFixed(1)}%</p>
                    </div>
                  ))}
                </div>
              </>
            )}
            {medicalTextResult.key_phrases && (
              <>
                <h3>关键短语提取</h3>
                <div className="feed">
                  {medicalTextResult.key_phrases.map((phrase, index) => (
                    <div key={index} className="feed-item">
                      <p>{phrase}</p>
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        ) : (
          <p className="muted">输入病历文本后点击执行分析。</p>
        )}
      </article>
    </section>
  )
}

export default MedicalTextSection
