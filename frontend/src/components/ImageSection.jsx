function ImageSection({
  imageFolderName,
  mhdFile,
  rawFile,
  imageResult,
  imageInfo,
  busy,
  onFolderChange,
  onSubmit,
}) {
  return (
    <section className="grid image-grid">
      <form className="panel form-panel" onSubmit={onSubmit}>
        <div className="panel-head">
          <h2>CT 影像识别</h2>
          <p className="muted">上传包含 `.mhd + .raw` 的文件夹，系统会自动定位最可疑切片。</p>
        </div>
        <label className="dropzone">
          <input type="file" webkitdirectory="" directory="" multiple onChange={onFolderChange} />
          <span>{imageFolderName || '选择 CT 文件夹'}</span>
          <small>自动匹配 `.mhd` 和 `.raw`</small>
        </label>
        <div className="file-list">
          <div className="summary-row">
            <span>.mhd</span>
            <strong>{mhdFile?.name ?? '未找到'}</strong>
          </div>
          <div className="summary-row">
            <span>.raw</span>
            <strong>{rawFile?.name ?? '未找到'}</strong>
          </div>
        </div>
        <button className="primary-button" type="submit" disabled={busy || !mhdFile || !rawFile}>
          {busy ? '分析中...' : '开始影像识别'}
        </button>
        <p className="muted">影像模型准确率：{imageInfo?.metrics ? `${(imageInfo.metrics.accuracy * 100).toFixed(1)}%` : '未训练'}</p>
      </form>

      <article className="panel result-panel">
        <h2>影像结果</h2>
        {imageResult ? (
          <>
            <p className="result-title">{imageResult.label}</p>
            <p className="result-score">阳性概率 {(imageResult.probability * 100).toFixed(1)}%</p>
            <div className="three-up">
              <figure>
                <img src={imageResult.slice_image} alt="定位切片" />
                <figcaption>定位切片 #{imageResult.slice_index}</figcaption>
              </figure>
              <figure>
                <img src={imageResult.preview_image} alt="模型输入 patch" />
                <figcaption>模型输入 patch</figcaption>
              </figure>
              <figure>
                <img src={imageResult.heatmap_image} alt="热力图" />
                <figcaption>判别热力图</figcaption>
              </figure>
            </div>
          </>
        ) : (
          <p className="muted">选择文件夹并完成识别后，这里会显示切片图和热力图。</p>
        )}
      </article>
    </section>
  )
}

export default ImageSection
