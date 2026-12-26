
import React, { useEffect, useRef, useState } from 'react'
import {
  Card,
  Button,
  Tag,
  Statistic,
  Row,
  Col,
  Select,
  Slider,
  message,
  Space,
  Divider
} from 'antd'
import {
  VideoCameraOutlined,
  PlayCircleOutlined,
  PauseCircleOutlined,
  StopOutlined,
  CameraOutlined
} from '@ant-design/icons'
import axios from 'axios'

const CLASS_NAMES = {
  0: '少锡',
  1: '多锡',
  2: '焊接桥连',
  3: '焊接空洞',
  4: '元器件缺失',
  5: '元器件偏移',
  6: '烧损',
  7: '物理损伤',
  8: '氧化'
}

export default function Detection() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const captureRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const animationRef = useRef(null)
  const busyRef = useRef(false)
  const boxesRef = useRef([])

  const [cameraOn, setCameraOn] = useState(false)
  const [detecting, setDetecting] = useState(false)
  const [loading, setLoading] = useState(false)
  const [conf, setConf] = useState(0.25)
  const [interval, setIntervalValue] = useState(1200)

  const [totalImages, setTotalImages] = useState(0)
  const [totalDefects, setTotalDefects] = useState(0)
  const [currentDefects, setCurrentDefects] = useState([])
  const [inferenceMs, setInferenceMs] = useState(0)
  const [device, setDevice] = useState('--')
  const [lastTime, setLastTime] = useState('--')
  const [errorText, setErrorText] = useState('')

  // 启动电脑摄像头
  const startCamera = async () => {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        message.error('浏览器不支持摄像头，请使用 localhost 访问')
        return
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 }
        }
      })

      streamRef.current = stream
      videoRef.current.srcObject = stream

      await videoRef.current.play()

      setCameraOn(true)
      setErrorText('')
      message.success('摄像头启动成功')

    } catch (error) {
      console.error(error)
      message.error('摄像头启动失败，请检查摄像头权限')
    }
  }

  // 停止摄像头
  const stopCamera = () => {
    stopDetection()

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    boxesRef.current = []
    setCurrentDefects([])
    setCameraOn(false)

    const canvas = canvasRef.current
    if (canvas) {
      const ctx = canvas.getContext('2d')
      ctx.clearRect(0, 0, canvas.width, canvas.height)
    }

    message.info('摄像头已关闭')
  }

  // 向 Flask 发送图片
  const predictFrame = async () => {
    if (busyRef.current) return
    if (!videoRef.current || !captureRef.current) return

    const video = videoRef.current

    if (!video.videoWidth || !video.videoHeight) return

    busyRef.current = true
    setLoading(true)

    try {
      const capture = captureRef.current
      const ctx = capture.getContext('2d')

      capture.width = video.videoWidth
      capture.height = video.videoHeight

      ctx.drawImage(video, 0, 0, capture.width, capture.height)

      const blob = await new Promise(resolve => {
        capture.toBlob(resolve, 'image/jpeg', 0.85)
      })

      if (!blob) {
        throw new Error('视频帧截取失败')
      }

      const formData = new FormData()
      formData.append('image', blob, 'camera_frame.jpg')
      formData.append('conf', String(conf))
      formData.append('iou', '0.45')
      formData.append('imgsz', '640')

      const response = await axios.post(
        '/api/detection/predict',
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data'
          },
          timeout: 30000
        }
      )

      const result = response.data

      if (result.code !== 200 || !result.data) {
        throw new Error(result.message || '检测失败')
      }

      const data = result.data
      const detections = data.detections || []

      boxesRef.current = detections

      setCurrentDefects(detections)
      setTotalImages(value => value + 1)
      setTotalDefects(value => value + (data.total_defects || detections.length))
      setInferenceMs(data.inference_ms || 0)
      setDevice(data.device || '--')
      setLastTime(new Date().toLocaleTimeString())

      setErrorText('')

    } catch (error) {
      console.error('YOLO26 检测失败:', error)

      const msg = error.response?.data?.message || error.message
      setErrorText(msg || '检测请求失败')

    } finally {
      busyRef.current = false
      setLoading(false)
    }
  }

  // 开始实时检测
  const startDetection = async () => {
    if (!cameraOn) {
      message.warning('请先启动摄像头')
      return
    }

    if (detecting) return

    setDetecting(true)
    boxesRef.current = []

    await predictFrame()

    timerRef.current = window.setInterval(() => {
      predictFrame()
    }, interval)
  }

  // 暂停检测
  const stopDetection = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }

    setDetecting(false)
  }

  // 绘制检测框
  useEffect(() => {
    let running = true

    const draw = () => {
      if (!running) return

      const video = videoRef.current
      const canvas = canvasRef.current

      if (video && canvas && video.videoWidth && video.videoHeight) {
        const rect = video.getBoundingClientRect()

        const dpr = window.devicePixelRatio || 1
        const width = Math.round(rect.width * dpr)
        const height = Math.round(rect.height * dpr)

        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width
          canvas.height = height
        }

        const ctx = canvas.getContext('2d')
        ctx.clearRect(0, 0, canvas.width, canvas.height)

        const scaleX = canvas.width / video.videoWidth
        const scaleY = canvas.height / video.videoHeight

        const boxes = boxesRef.current || []

        boxes.forEach(item => {
          const [x1, y1, x2, y2] = item.bbox || []

          if (![x1, y1, x2, y2].every(Number.isFinite)) return

          const x = x1 * scaleX
          const y = y1 * scaleY
          const w = (x2 - x1) * scaleX
          const h = (y2 - y1) * scaleY

          const name = CLASS_NAMES[item.class_id] || item.class_name || '未知缺陷'
          const confidence = ((item.confidence || 0) * 100).toFixed(1)

          ctx.strokeStyle = '#ff3838'
          ctx.lineWidth = Math.max(2, 2 * dpr)
          ctx.strokeRect(x, y, w, h)

          const label = `${name} ${confidence}%`

          ctx.font = `${14 * dpr}px Arial`
          const textWidth = ctx.measureText(label).width
          const labelHeight = 24 * dpr

          ctx.fillStyle = '#ff3838'
          ctx.fillRect(
            x,
            Math.max(0, y - labelHeight),
            textWidth + 12 * dpr,
            labelHeight
          )

          ctx.fillStyle = '#ffffff'
          ctx.fillText(
            label,
            x + 6 * dpr,
            Math.max(17 * dpr, y - 7 * dpr)
          )
        })
      }

      animationRef.current = requestAnimationFrame(draw)
    }

    draw()

    return () => {
      running = false
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current)
      }
    }
  }, [])

  // 根据间隔设置重新启动定时检测
  useEffect(() => {
    if (detecting) {
      stopDetection()
      startDetection()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [interval])

  // 页面退出时释放摄像头
  useEffect(() => {
    return () => {
      if (timerRef.current) {
        window.clearInterval(timerRef.current)
      }

      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current)
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }
    }
  }, [])

  return (
    <div style={{ padding: 24, background: '#f5f7fa', minHeight: '100vh' }}>

      <div style={{ marginBottom: 20 }}>
        <h2 style={{ margin: 0 }}>PCB-Vision 实时缺陷检测</h2>
        <span style={{ color: '#888' }}>
          YOLO26 电子元器件视觉检测系统
        </span>
      </div>

      <Row gutter={[16, 16]}>
        <Col xs={12} md={6}>
          <Card>
            <Statistic
              title="检测帧数"
              value={totalImages}
              suffix="帧"
            />
          </Card>
        </Col>

        <Col xs={12} md={6}>
          <Card>
            <Statistic
              title="累计缺陷数"
              value={totalDefects}
              valueStyle={{ color: '#cf1322' }}
            />
          </Card>
        </Col>

        <Col xs={12} md={6}>
          <Card>
            <Statistic
              title="当前缺陷数"
              value={currentDefects.length}
            />
          </Card>
        </Col>

        <Col xs={12} md={6}>
          <Card>
            <Statistic
              title="推理耗时"
              value={inferenceMs}
              suffix="ms"
            />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>

        <Col xs={24} lg={17}>
          <Card
            title={
              <Space>
                <VideoCameraOutlined />
                实时摄像头画面
                {cameraOn
                  ? <Tag color="success">摄像头已连接</Tag>
                  : <Tag>未连接</Tag>}
                {detecting
                  ? <Tag color="processing">检测中</Tag>
                  : <Tag color="default">已暂停</Tag>}
              </Space>
            }
          >

            <div style={{
              position: 'relative',
              width: '100%',
              background: '#111',
              overflow: 'hidden',
              borderRadius: 8,
              aspectRatio: '16 / 9'
            }}>

              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                style={{
                  width: '100%',
                  height: '100%',
                  objectFit: 'contain',
                  display: 'block'
                }}
              />

              <canvas
                ref={canvasRef}
                style={{
                  position: 'absolute',
                  left: 0,
                  top: 0,
                  width: '100%',
                  height: '100%',
                  pointerEvents: 'none'
                }}
              />

              {!cameraOn && (
                <div style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: '#fff'
                }}>
                  <Space direction="vertical" align="center">
                    <CameraOutlined style={{ fontSize: 48 }} />
                    <span>请启动摄像头</span>
                  </Space>
                </div>
              )}
            </div>

            <canvas
              ref={captureRef}
              style={{ display: 'none' }}
            />

            <Divider />

            <Space wrap>
              <Button
                type="primary"
                icon={<VideoCameraOutlined />}
                onClick={startCamera}
                disabled={cameraOn}
              >
                启动摄像头
              </Button>

              <Button
                type="primary"
                icon={<PlayCircleOutlined />}
                onClick={startDetection}
                disabled={!cameraOn || detecting}
              >
                开始检测
              </Button>

              <Button
                icon={<PauseCircleOutlined />}
                onClick={stopDetection}
                disabled={!detecting}
              >
                暂停检测
              </Button>

              <Button
                danger
                icon={<StopOutlined />}
                onClick={stopCamera}
                disabled={!cameraOn}
              >
                关闭摄像头
              </Button>
            </Space>

          </Card>
        </Col>

        <Col xs={24} lg={7}>
          <Card title="检测参数">
            <div style={{ marginBottom: 24 }}>
              <div style={{ marginBottom: 10 }}>置信度阈值：{conf}</div>
              <Slider
                min={0.1}
                max={0.9}
                step={0.05}
                value={conf}
                onChange={setConf}
                disabled={detecting}
              />
            </div>

            <div style={{ marginBottom: 10 }}>检测间隔</div>
            <Select
              style={{ width: '100%' }}
              value={interval}
              onChange={setIntervalValue}
              options={[
                { label: '每 0.8 秒', value: 800 },
                { label: '每 1.2 秒', value: 1200 },
                { label: '每 1.5 秒', value: 1500 },
                { label: '每 2 秒', value: 2000 },
                { label: '每 3 秒', value: 3000 }
              ]}
            />

            <Divider />

            <p>运行设备：{device}</p>
            <p>最近检测：{lastTime}</p>
            <p>请求状态：{loading ? '正在检测' : '空闲'}</p>

            {errorText && (
              <Tag color="error">{errorText}</Tag>
            )}
          </Card>

          <Card title="当前缺陷明细" style={{ marginTop: 16 }}>
            {currentDefects.length === 0 ? (
              <span style={{ color: '#999' }}>暂未检测到缺陷</span>
            ) : (
              currentDefects.map((item, index) => (
                <div
                  key={index}
                  style={{
                    padding: 10,
                    marginBottom: 8,
                    background: '#fff1f0',
                    borderRadius: 6
                  }}
                >
                  <div>
                    <Tag color="red">
                      {CLASS_NAMES[item.class_id] || item.class_name}
                    </Tag>
                  </div>
                  <div style={{ marginTop: 6 }}>
                    置信度：
                    {((item.confidence || 0) * 100).toFixed(2)}%
                  </div>
                </div>
              ))
            )}
          </Card>
        </Col>
      </Row>
    </div>
  )
}
