export const API_BASE = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

export const defaultClinicalValues = {
  DGN: 'DGN3',
  PRE4: 3.2,
  PRE5: 2.6,
  PRE6: 'PRZ1',
  PRE7: false,
  PRE8: false,
  PRE9: false,
  PRE10: false,
  PRE11: false,
  PRE14: 'OC12',
  PRE17: false,
  PRE19: false,
  PRE25: true,
  PRE30: false,
  PRE32: false,
  AGE: 60,
}

export const defaultLabReportValues = {
  white_blood_cell: 7.0,
  neutrophil_ratio: 0.65,
  lymphocyte_ratio: 0.30,
  c_reactive_protein: 5.0,
  erythrocyte_sedimentation_rate: 15.0,
  procalcitonin: 0.05,
  temperature: 36.5,
  heart_rate: 78,
  respiratory_rate: 18,
  oxygen_saturation: 98.0,
}

export const defaultLabReportFeatures = [
  { name: 'white_blood_cell', label: '白细胞计数', type: 'numeric' },
  { name: 'neutrophil_ratio', label: '中性粒细胞比率', type: 'numeric' },
  { name: 'lymphocyte_ratio', label: '淋巴细胞比率', type: 'numeric' },
  { name: 'c_reactive_protein', label: 'C反应蛋白', type: 'numeric' },
  { name: 'erythrocyte_sedimentation_rate', label: '血沉', type: 'numeric' },
  { name: 'procalcitonin', label: '降钙素原', type: 'numeric' },
  { name: 'temperature', label: '体温', type: 'numeric' },
  { name: 'heart_rate', label: '心率', type: 'numeric' },
  { name: 'respiratory_rate', label: '呼吸频率', type: 'numeric' },
  { name: 'oxygen_saturation', label: '血氧饱和度', type: 'numeric' },
]

export const defaultMedicalText = ''

export const systemTabs = [
  ['dashboard', '系统总览'],
  ['clinical', '指标预测'],
  ['medicalText', '病历文本'],
  ['labReport', '检测报告'],
  ['image', '影像识别'],
  ['multimodal', '多模态融合'],
  ['consult', '在线问诊'],
]
