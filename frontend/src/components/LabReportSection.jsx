function LabReportSection({
  labReportValues,
  labReportResult,
  labReportFeatures,
  busy,
  onValueChange,
  onSubmit,
  onTrain,
}) {
  return (
    <section className="grid feature-grid">
      <form className="panel form-panel" onSubmit={onSubmit}>
        <div className="panel-head">
          <h2>检测报告分析</h2>
          <button className="secondary-button" type="button" onClick={onTrain} disabled={busy.trainLabReport}>
            {busy.trainLabReport ? '训练中...' : '重训检测报告模型'}
          </button>
        </div>
        <p className="muted">MLP多层感知机模型，处理10项检验指标</p>
        <div className="form-grid">
          {labReportFeatures.map((feature) => (
            <label key={feature.name}>
              <span>{feature.label}</span>
              {feature.type === 'categorical' ? (
                <select value={labReportValues[feature.name]} onChange={(event) => onValueChange(feature.name, event.target.value)}>
                  {feature.options.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              ) : feature.type === 'boolean' ? (
                <select value={labReportValues[feature.name] ? 'true' : 'false'} onChange={(event) => onValueChange(feature.name, event.target.value === 'true')}>
                  <option value="false">否</option>
                  <option value="true">是</option>
                </select>
              ) : (
                <input type="number" step="0.01" value={labReportValues[feature.name]} onChange={(event) => onValueChange(feature.name, Number(event.target.value))} />
              )}
            </label>
          ))}
        </div>
        <button className="primary-button" type="submit" disabled={busy.labReport}>
          {busy.labReport ? '分析中...' : '执行检测报告分析'}
        </button>
      </form>

      <article className="panel result-panel">
        <h2>检测报告分析结果</h2>
        {labReportResult ? (
          <>
            <p className="result-title">{labReportResult.label}</p>
            <p className="result-score">风险概率 {(labReportResult.probability * 100).toFixed(1)}%</p>
            {labReportResult.top_factors && (
              <>
                <h3>主要影响因素</h3>
                <div className="feed">
                  {labReportResult.top_factors.map((item) => (
                    <div key={item.feature} className="feed-item">
                      <strong>{item.feature}</strong>
                      <p>影响值 {item.impact}</p>
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        ) : (
          <p className="muted">填写检验指标后点击执行分析。</p>
        )}
      </article>
    </section>
  )
}

export default LabReportSection
