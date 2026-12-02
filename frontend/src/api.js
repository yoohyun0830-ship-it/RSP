import axios from 'axios'

const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || '/', timeout: 15000 })
export const modelInfo = signal => api.get('/api/model/info', { signal }).then(response => response.data)

export function predict(file, signal) {
  const form = new FormData()
  form.append('file', file, file.name || 'webcam.jpg')
  return api.post('/api/gesture', form, { signal }).then(response => response.data)
}

export function requestError(error) {
  if (error.code === 'ECONNABORTED') return '인식 요청 시간이 초과되었습니다. 다시 시도하세요.'
  if (typeof error.response?.data?.detail === 'string') return error.response.data.detail
  if (error.response) return '이미지를 분석할 수 없습니다. 입력을 확인하세요.'
  return error.message === 'capture'
    ? '카메라 영상이 준비되면 다시 시도하세요.'
    : 'FastAPI 서버에 연결할 수 없습니다. 서버 실행 상태를 확인하세요.'
}
