import { useCallback, useEffect, useMemo, useState } from 'react'
import './App.css'
import ClinicalSection from './components/ClinicalSection'
import ConsultSection from './components/ConsultSection'
import DashboardSection from './components/DashboardSection'
import ImageSection from './components/ImageSection'
import LoginScreen from './components/LoginScreen'
import SystemLayout from './components/SystemLayout'
import MedicalTextSection from './components/MedicalTextSection'
import LabReportSection from './components/LabReportSection'
import MultimodalSection from './components/MultimodalSection'
import { clearStoredAuth, loadStoredToken, loadStoredUser, persistAuth } from './lib/authStorage'
import { API_BASE, defaultClinicalValues, defaultLabReportValues, defaultMedicalText, defaultLabReportFeatures } from './lib/config'

function App() {
  const [token, setToken] = useState(loadStoredToken)
  const [user, setUser] = useState(loadStoredUser)
  const [authMode, setAuthMode] = useState('login')
  const [authForm, setAuthForm] = useState({ username: 'admin', password: 'admin123', full_name: '' })
  const [authError, setAuthError] = useState('')
  const [activeTab, setActiveTab] = useState('dashboard')
  const [dashboard, setDashboard] = useState(null)
  const [clinicalFeatures, setClinicalFeatures] = useState([])
  const [clinicalValues, setClinicalValues] = useState(defaultClinicalValues)
  const [clinicalResult, setClinicalResult] = useState(null)
  const [consultQuestion, setConsultQuestion] = useState('肺结节一般多久复查一次 CT？')
  const [consultResult, setConsultResult] = useState(null)
  const [consultHistory, setConsultHistory] = useState([])
  const [currentSessionId, setCurrentSessionId] = useState(null)
  const [currentSessionMessages, setCurrentSessionMessages] = useState([])
  const [imageFolderName, setImageFolderName] = useState('')
  const [mhdFile, setMhdFile] = useState(null)
  const [rawFile, setRawFile] = useState(null)
  const [imageResult, setImageResult] = useState(null)
  const [imageInfo, setImageInfo] = useState(null)
  const [medicalText, setMedicalText] = useState(defaultMedicalText)
  const [medicalTextResult, setMedicalTextResult] = useState(null)
  const [labReportValues, setLabReportValues] = useState(defaultLabReportValues)
  const [labReportResult, setLabReportResult] = useState(null)
  const [labReportFeatures, setLabReportFeatures] = useState(defaultLabReportFeatures)
  const [multimodalResult, setMultimodalResult] = useState(null)
  const [multimodalInfo, setMultimodalInfo] = useState(null)
  const [systemMessage, setSystemMessage] = useState('')
  const [busy, setBusy] = useState({
    auth: false,
    clinical: false,
    consult: false,
    image: false,
    trainClinical: false,
    trainImage: false,
    medicalText: false,
    labReport: false,
    trainLabReport: false,
    multimodal: false,
    trainMultimodal: false
  })

  const authHeaders = useMemo(
    () => ({
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    }),
    [token],
  )

  const apiFetch = useCallback(async (path, options = {}) => {
    const response = await fetch(`${API_BASE}${path}`, options)
    const data = await response.json()
    if (!response.ok) {
      throw new Error(data.detail ?? '请求失败')
    }
    return data
  }, [])

  const fetchDashboard = useCallback(async () => {
    const data = await apiFetch('/dashboard/summary', { headers: authHeaders })
    setDashboard(data)
  }, [apiFetch, authHeaders])

  const fetchClinicalFeatures = useCallback(async () => {
    const data = await apiFetch('/clinical/features')
    setClinicalFeatures(data.features)
  }, [apiFetch])

  const fetchConsultHistory = useCallback(async () => {
    const data = await apiFetch('/ai/history', { headers: authHeaders })
    setConsultHistory(data)
  }, [apiFetch, authHeaders])

  const fetchImageInfo = useCallback(async () => {
    const data = await apiFetch('/image/model-info')
    setImageInfo(data)
  }, [apiFetch])

  const fetchLabReportFeatures = useCallback(async () => {
    try {
      const data = await apiFetch('/multimodal/features')
      setLabReportFeatures(data.report_features)
    } catch (error) {
      console.error('Failed to fetch lab report features:', error)
    }
  }, [apiFetch])

  const fetchMultimodalInfo = useCallback(async () => {
    try {
      const data = await apiFetch('/multimodal/fusion/model-info')
      setMultimodalInfo(data)
    } catch (error) {
      console.error('Failed to fetch multimodal info:', error)
    }
  }, [apiFetch])

  useEffect(() => {
    if (!token) {
      return
    }

    async function loadInitialData() {
      await Promise.all([
        fetchDashboard(),
        fetchClinicalFeatures(),
        fetchConsultHistory(),
        fetchImageInfo(),
        fetchLabReportFeatures(),
        fetchMultimodalInfo()
      ])
    }

    loadInitialData()
  }, [token, fetchDashboard, fetchClinicalFeatures, fetchConsultHistory, fetchImageInfo, fetchLabReportFeatures, fetchMultimodalInfo])

  function handleAuthSuccess(nextToken, nextUser) {
    setToken(nextToken)
    setUser(nextUser)
    persistAuth(nextToken, nextUser)
  }

  function handleAuthFormChange(field, value) {
    setAuthForm((current) => ({ ...current, [field]: value }))
  }

  function logout() {
    setToken('')
    setUser(null)
    setDashboard(null)
    clearStoredAuth()
  }

  async function submitAuth(event) {
    event.preventDefault()
    setBusy((current) => ({ ...current, auth: true }))
    setAuthError('')
    try {
      const path = authMode === 'login' ? '/auth/login' : '/auth/register'
      const payload = authMode === 'login' ? { username: authForm.username, password: authForm.password } : authForm
      const data = await apiFetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      handleAuthSuccess(data.token, data.user)
      setSystemMessage('登录成功，系统数据已刷新。')
    } catch (error) {
      setAuthError(error.message)
    } finally {
      setBusy((current) => ({ ...current, auth: false }))
    }
  }

  async function submitClinicalPrediction(event) {
    event.preventDefault()
    setBusy((current) => ({ ...current, clinical: true }))
    setSystemMessage('')
    try {
      const data = await apiFetch('/clinical/predict', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ values: clinicalValues }),
      })
      setClinicalResult(data)
      fetchDashboard()
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, clinical: false }))
    }
  }

  async function trainClinicalModel() {
    setBusy((current) => ({ ...current, trainClinical: true }))
    try {
      await apiFetch('/clinical/train?force=true', { method: 'POST', headers: authHeaders })
      fetchClinicalFeatures()
      fetchDashboard()
      setSystemMessage('结构化指标模型已重新训练。')
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, trainClinical: false }))
    }
  }

  async function submitConsult(event) {
    event.preventDefault()
    setBusy((current) => ({ ...current, consult: true }))
    setSystemMessage('')
    try {
      const data = await apiFetch('/ai/chat', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          question: consultQuestion,
          session_id: currentSessionId
        }),
      })
      setConsultResult(data)
      setCurrentSessionId(data.session_id)
      // 添加到当前会话消息列表
      setCurrentSessionMessages((prev) => [...prev, { question: consultQuestion, answer: data.answer, provider: data.provider }])
      setConsultQuestion('') // 清空输入框
      fetchDashboard()
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, consult: false }))
    }
  }

  function startNewSession() {
    // 将当前会话归入历史
    if (currentSessionId && currentSessionMessages.length > 0) {
      fetchConsultHistory()
    }
    // 重置当前会话
    setCurrentSessionId(null)
    setCurrentSessionMessages([])
    setConsultResult(null)
    setConsultQuestion('')
    setSystemMessage('已开始新对话')
  }

  function handleImageFolder(event) {
    const files = Array.from(event.target.files ?? [])
    const nextMhd = files.find((file) => file.name.toLowerCase().endsWith('.mhd')) ?? null
    const nextRaw = files.find((file) => file.name.toLowerCase().endsWith('.raw')) ?? null
    setImageFolderName(files[0]?.webkitRelativePath?.split('/')[0] ?? '')
    setMhdFile(nextMhd)
    setRawFile(nextRaw)
    setImageResult(null)
    setSystemMessage(nextMhd && nextRaw ? '' : '所选文件夹中没有同时找到 .mhd 和 .raw 文件。')
  }

  async function submitImagePrediction(event) {
    event.preventDefault()
    if (!mhdFile || !rawFile) {
      setSystemMessage('请先选择包含 .mhd 和 .raw 的文件夹。')
      return
    }
    setBusy((current) => ({ ...current, image: true }))
    const formData = new FormData()
    formData.append('mhd_file', mhdFile)
    formData.append('raw_file', rawFile)
    try {
      const response = await fetch(`${API_BASE}/image/predict`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        body: formData,
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail ?? '影像预测失败')
      }
      setImageResult(data)
      fetchDashboard()
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, image: false }))
    }
  }

  async function trainImageModel() {
    setBusy((current) => ({ ...current, trainImage: true }))
    try {
      await apiFetch('/image/train?force=true', { method: 'POST', headers: authHeaders })
      fetchImageInfo()
      fetchDashboard()
      setSystemMessage('影像模型已重新训练。')
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, trainImage: false }))
    }
  }

  async function submitMedicalText(event) {
    event.preventDefault()
    setBusy((current) => ({ ...current, medicalText: true }))
    setSystemMessage('')
    try {
      const data = await apiFetch('/multimodal/text/predict', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ text: medicalText }),
      })
      setMedicalTextResult(data)
      fetchDashboard()
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, medicalText: false }))
    }
  }

  async function submitLabReport(event) {
    event.preventDefault()
    setBusy((current) => ({ ...current, labReport: true }))
    setSystemMessage('')
    try {
      const data = await apiFetch('/multimodal/report/predict', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ values: labReportValues }),
      })
      setLabReportResult(data)
      fetchDashboard()
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, labReport: false }))
    }
  }

  async function trainLabReportModel() {
    setBusy((current) => ({ ...current, trainLabReport: true }))
    try {
      await apiFetch('/multimodal/train?force=true', { method: 'POST', headers: authHeaders })
      fetchLabReportFeatures()
      fetchDashboard()
      setSystemMessage('检测报告模型已重新训练。')
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, trainLabReport: false }))
    }
  }

  async function submitMultimodal() {
    setBusy((current) => ({ ...current, multimodal: true }))
    setSystemMessage('')
    try {
      const data = await apiFetch('/multimodal/fusion/predict', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          text: medicalText,
          report_values: labReportValues
        }),
      })
      setMultimodalResult(data)
      fetchDashboard()
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, multimodal: false }))
    }
  }

  async function trainMultimodalModel() {
    setBusy((current) => ({ ...current, trainMultimodal: true }))
    try {
      await apiFetch('/multimodal/train?force=true', { method: 'POST', headers: authHeaders })
      fetchMultimodalInfo()
      fetchDashboard()
      setSystemMessage('多模态融合模型已重新训练。')
    } catch (error) {
      setSystemMessage(error.message)
    } finally {
      setBusy((current) => ({ ...current, trainMultimodal: false }))
    }
  }

  if (!token) {
    return (
      <LoginScreen
        authMode={authMode}
        authForm={authForm}
        authError={authError}
        busy={busy.auth}
        onAuthModeChange={setAuthMode}
        onAuthFormChange={handleAuthFormChange}
        onSubmit={submitAuth}
      />
    )
  }

  return (
    <SystemLayout user={user} activeTab={activeTab} systemMessage={systemMessage} onTabChange={setActiveTab} onLogout={logout}>
      {activeTab === 'dashboard' ? (
        <DashboardSection dashboard={dashboard} onTrainImage={trainImageModel} trainImageBusy={busy.trainImage} />
      ) : null}

      {activeTab === 'clinical' ? (
        <ClinicalSection
          clinicalFeatures={clinicalFeatures}
          clinicalValues={clinicalValues}
          clinicalResult={clinicalResult}
          busy={busy}
          onValueChange={(name, value) => setClinicalValues((current) => ({ ...current, [name]: value }))}
          onTrain={trainClinicalModel}
          onSubmit={submitClinicalPrediction}
        />
      ) : null}

      {activeTab === 'image' ? (
        <ImageSection
          imageFolderName={imageFolderName}
          mhdFile={mhdFile}
          rawFile={rawFile}
          imageResult={imageResult}
          imageInfo={imageInfo}
          busy={busy.image}
          onFolderChange={handleImageFolder}
          onSubmit={submitImagePrediction}
        />
      ) : null}

      {activeTab === 'consult' ? (
        <ConsultSection
          consultQuestion={consultQuestion}
          consultResult={consultResult}
          consultHistory={consultHistory}
          currentSessionMessages={currentSessionMessages}
          busy={busy.consult}
          onQuestionChange={setConsultQuestion}
          onSubmit={submitConsult}
          onNewSession={startNewSession}
          currentSessionId={currentSessionId}
        />
      ) : null}

      {activeTab === 'medicalText' ? (
        <MedicalTextSection
          medicalText={medicalText}
          medicalTextResult={medicalTextResult}
          busy={busy.medicalText}
          onTextChange={setMedicalText}
          onSubmit={submitMedicalText}
        />
      ) : null}

      {activeTab === 'labReport' ? (
        <LabReportSection
          labReportValues={labReportValues}
          labReportResult={labReportResult}
          labReportFeatures={labReportFeatures}
          busy={busy}
          onValueChange={(name, value) => setLabReportValues((current) => ({ ...current, [name]: value }))}
          onTrain={trainLabReportModel}
          onSubmit={submitLabReport}
        />
      ) : null}

      {activeTab === 'multimodal' ? (
        <MultimodalSection
          multimodalResult={multimodalResult}
          busy={busy}
          onSubmit={submitMultimodal}
          multimodalInfo={multimodalInfo}
          onTrain={trainMultimodalModel}
        />
      ) : null}
    </SystemLayout>
  )
}

export default App
