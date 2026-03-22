function ChartList({ items }) {
  const maxValue = Math.max(...items.map((item) => item.value), 1)

  return (
    <div className="chart-list">
      {items.map((item) => (
        <div key={item.label} className="chart-row">
          <span>{item.label}</span>
          <div className="chart-bar">
            <div style={{ width: `${(item.value / maxValue) * 100}%` }} />
          </div>
          <strong>{item.value}</strong>
        </div>
      ))}
    </div>
  )
}

export default ChartList
