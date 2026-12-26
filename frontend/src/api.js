import axios from 'axios'

const api = axios.create({ baseURL: '', timeout: 180000 })

export const getHealth = () => api.get('/api/health')
export const getRecords = (limit = 200) => api.get('/api/records', { params: { limit } })
export const predictImage = (file, conf = 0.25, iou = 0.45, imgsz = 640) => {
  const form = new FormData()
  form.append('image', file)
  form.append('conf', String(conf))
  form.append('iou', String(iou))
  form.append('imgsz', String(imgsz))
  return api.post('/api/detection/predict', form)
}
export const assetUrl = (path) => path ? path : ''
export default api
