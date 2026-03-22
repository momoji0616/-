import ChartList from './ChartList'

function DashboardSection({ dashboard, onTrainImage, trainImageBusy }) {
  if (!dashboard) {
    return null
  }

  return (
    <section className="grid dashboard-grid">
      <article className="panel stats-panel">
        <h2>系统概况</h2>
        <div className="stats-grid">
          <div className="stat-box">
            <span>用户数</span>
            <strong>{dashboard.stats.users}</strong>
          </div>
          <div className="stat-box">
            <span>问诊记录数</span>
            <strong>{dashboard.stats.consults}</strong>
          </div>
          <div className="stat-box">
            <span>指标预测数</span>
            <strong>{dashboard.stats.clinical_predictions}</strong>
          </div>
          <div className="stat-box">
            <span>影像预测数</span>
            <strong>{dashboard.stats.image_predictions}</strong>
          </div>
        </div>
      </article>

      <article className="panel">
        <h2>公开数据集风险分布</h2>
        <ChartList items={dashboard.clinical_dataset.risk_distribution} />
        <p className="muted">样本量：{dashboard.clinical_dataset.dataset_size}</p>
      </article>

      <article className="panel">
        <h2>年龄分布</h2>
        <ChartList items={dashboard.clinical_dataset.age_distribution} />
      </article>

      <article className="panel">
        <h2>诊断分组分布</h2>
        <ChartList items={dashboard.clinical_dataset.diagnosis_distribution.slice(0, 6)} />
      </article>

      <article className="panel">
        <h2>最近问诊</h2>
        <div className="feed">
          {dashboard.recent_consults.length ? (
            dashboard.recent_consults.map((item) => (
              <div key={`${item.created_at}-${item.question}`} className="feed-item">
                <p>{item.question}</p>
              </div>
            ))
          ) : (
            <p className="muted">暂无问诊记录</p>
          )}
        </div>
      </article>

      <article className="panel">
        <h2>影像模型</h2>
        <p className="muted">
          当前测试集准确率：{dashboard.image_model?.accuracy ? `${(dashboard.image_model.accuracy * 100).toFixed(1)}%` : '未训练'}
        </p>
        <button className="primary-button" onClick={onTrainImage} disabled={trainImageBusy}>
          {trainImageBusy ? '训练中...' : '重训影像模型'}
        </button>
      </article>
    </section>
  )
}

export default DashboardSection
