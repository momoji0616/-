function MultimodalSection({
  multimodalResult,
  busy,
  onSubmit,
  multimodalInfo,
  onTrain,
}) {
  return (
    <section className="grid multimodal-grid">
      <article className="panel">
        <div className="panel-head">
          <h2>多模态融合诊断</h2>
          <button className="secondary-button" type="button" onClick={onTrain} disabled={busy.trainMultimodal}>
            {busy.trainMultimodal ? '训练中...' : '重训融合模型'}
          </button>
        </div>
        <p className="muted">特征级融合，自动学习模态权重 · 准确率：{multimodalInfo?.accuracy ? `${(multimodalInfo.accuracy * 100).toFixed(2)}%` : '79.89%'}</p>
        
        <div className="panel-section">
          <h3>模态权重</h3>
          <div className="feed">
            <div className="feed-item">
              <strong>结构化指标</strong>
              <p>权重：{multimodalResult?.modal_weights?.clinical ? `${(multimodalResult.modal_weights.clinical * 100).toFixed(1)}%` : '35%'}</p>
            </div>
            <div className="feed-item">
              <strong>病历文本</strong>
              <p>权重：{multimodalResult?.modal_weights?.text ? `${(multimodalResult.modal_weights.text * 100).toFixed(1)}%` : '25%'}</p>
            </div>
            <div className="feed-item">
              <strong>检测报告</strong>
              <p>权重：{multimodalResult?.modal_weights?.lab ? `${(multimodalResult.modal_weights.lab * 100).toFixed(1)}%` : '20%'}</p>
            </div>
            <div className="feed-item">
              <strong>CT影像</strong>
              <p>权重：{multimodalResult?.modal_weights?.image ? `${(multimodalResult.modal_weights.image * 100).toFixed(1)}%` : '20%'}</p>
            </div>
          </div>
        </div>

        <button className="primary-button" onClick={onSubmit} disabled={busy.multimodal}>
          {busy.multimodal ? '融合分析中...' : '执行多模态融合诊断'}
        </button>
      </article>

      <article className="panel result-panel">
        <h2>融合诊断结果</h2>
        {multimodalResult ? (
          <>
            <p className="result-title">{multimodalResult.label}</p>
            <p className="result-score">最终风险概率 {(multimodalResult.probability * 100).toFixed(2)}%</p>
            
            <div className="panel-section">
              <h3>各模态预测结果</h3>
              <div className="feed">
                {multimodalResult.modal_predictions && Object.entries(multimodalResult.modal_predictions).map(([key, value]) => (
                  <div key={key} className="feed-item">
                    <strong>{getModalName(key)}</strong>
                    <p>预测：{value.label} · 概率 {(value.probability * 100).toFixed(1)}%</p>
                  </div>
                ))}
              </div>
            </div>

            {multimodalResult.confidence_score && (
              <div className="answer-box">
                <strong>融合置信度</strong>
                <p>{(multimodalResult.confidence_score * 100).toFixed(1)}% - {multimodalResult.confidence_level}</p>
              </div>
            )}
          </>
        ) : (
          <p className="muted">点击执行多模态融合诊断以获取综合分析结果。</p>
        )}
      </article>
    </section>
  )
}

function getModalName(key) {
  const names = {
    clinical: '结构化指标',
    text: '病历文本',
    lab: '检测报告',
    image: 'CT影像'
  }
  return names[key] || key
}

export default MultimodalSection
