function ClinicalSection({
  clinicalFeatures,
  clinicalValues,
  clinicalResult,
  busy,
  onValueChange,
  onTrain,
  onSubmit,
}) {
  return (
    <section className="grid feature-grid">
      <form className="panel form-panel" onSubmit={onSubmit}>
        <div className="panel-head">
          <h2>结构化指标预测</h2>
          <button className="secondary-button" type="button" onClick={onTrain} disabled={busy.trainClinical}>
            {busy.trainClinical ? '训练中...' : '重训指标模型'}
          </button>
        </div>
        <div className="form-grid">
          {clinicalFeatures.map((feature) => (
            <label key={feature.name}>
              <span>{feature.label}</span>
              {feature.type === 'categorical' ? (
                <select value={clinicalValues[feature.name]} onChange={(event) => onValueChange(feature.name, event.target.value)}>
                  {feature.options.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              ) : feature.type === 'boolean' ? (
                <select value={clinicalValues[feature.name] ? 'true' : 'false'} onChange={(event) => onValueChange(feature.name, event.target.value === 'true')}>
                  <option value="false">否</option>
                  <option value="true">是</option>
                </select>
              ) : (
                <input type="number" step="0.01" value={clinicalValues[feature.name]} onChange={(event) => onValueChange(feature.name, Number(event.target.value))} />
              )}
            </label>
          ))}
        </div>
        <button className="primary-button" type="submit" disabled={busy.clinical}>
          {busy.clinical ? '预测中...' : '执行预测'}
        </button>
      </form>

      <article className="panel result-panel">
        <h2>预测输出</h2>
        {clinicalResult ? (
          <>
            <p className="result-title">{clinicalResult.label}</p>
            <p className="result-score">风险概率 {(clinicalResult.probability * 100).toFixed(1)}%</p>
            <h3>主要影响因素</h3>
            <div className="feed">
              {clinicalResult.top_factors.map((item) => (
                <div key={item.feature} className="feed-item">
                  <strong>{item.feature}</strong>
                  <p>影响值 {item.impact}</p>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p className="muted">填写生理指标后点击执行预测。</p>
        )}
      </article>
    </section>
  )
}

export default ClinicalSection
