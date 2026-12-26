import React, { useEffect, useState } from 'react'
import {
  Alert, Button, Card, Col, Descriptions, Image, InputNumber, message,
  Row, Slider, Space, Spin, Tag, Typography, Upload,
} from 'antd'
import {
  InboxOutlined, PlayCircleOutlined, ReloadOutlined, CheckCircleOutlined,
  ScanOutlined, ThunderboltOutlined,
} from '@ant-design/icons'
import { predictImage } from '../api'

const { Dragger } = Upload

const labels = {
  insufficient_solder: '少锡',
  excess_solder: '多锡',
  solder_bridge: '桥连',
  solder_void: '焊接空洞',
  missing_component: '元器件缺失',
  shifted_component: '元器件偏移',
  burn: '烧损',
  physical_damage: '物理损伤',
  oxidation: '氧化',
}

export default function Detection() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.45)
  const [imgsz, setImgsz] = useState(640)

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview)
    }
  }, [preview])

  const beforeUpload = (f) => {
    if (!f.type.startsWith('image/')) {
      message.error('请选择图片文件')
      return Upload.LIST_IGNORE
    }
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    return false
  }

  const run = async () => {
    if (!file) {
      message.warning('请先选择一张 PCB 图片')
      return
    }
    setBusy(true)
    setResult(null)
    try {
      const res = await predictImage(file, conf, iou, imgsz)
      if (res.data?.code !== 200) {
        throw new Error(res.data?.message || '检测失败')
      }
      setResult(res.data.data)
      message.success('图像分析完成，检测结果已归档')
    } catch (e) {
      message.error(e.response?.data?.message || e.message || '检测请求失败，请检查 Flask 服务')
    } finally {
      setBusy(false)
    }
  }

  const reset = () => {
    setFile(null)
    setPreview('')
    setResult(null)
  }

  return (
    <div className="page-wrap">
      <div className="page-heading">
        <div>
          <Typography.Title level={3}>PCB 外观缺陷检测</Typography.Title>
          <Typography.Text type="secondary">
            上传待检测电路板图像，使用 YOLO26 视觉模型执行缺陷识别与定位
          </Typography.Text>
        </div>
        <Space size={8}>
          <Tag icon={<ScanOutlined />}>视觉检测工位 01</Tag>
          <Tag icon={<ThunderboltOutlined />}>YOLO26 · GPU</Tag>
        </Space>
      </div>

      <Row gutter={[16, 16]}>
        <Col xs={24} xl={9}>
          <Card
            title={<Space><ScanOutlined />检测任务配置</Space>}
            className="panel-card"
            extra={<span className="card-index">TASK / 01</span>}
          >
            <Dragger
              accept="image/*"
              maxCount={1}
              multiple={false}
              showUploadList={false}
              beforeUpload={beforeUpload}
              className="upload-zone"
            >
              <p className="ant-upload-drag-icon"><InboxOutlined /></p>
              <p className="ant-upload-text">导入 PCB 待检图像</p>
              <p className="ant-upload-hint">点击选择或将图像文件拖放至此处</p>
              <p className="ant-upload-hint">JPG / JPEG / PNG / BMP / WEBP / TIF</p>
            </Dragger>

            {file && (
              <div className="selected-file">
                <CheckCircleOutlined /> 已载入样本：{file.name}
              </div>
            )}

            <div className="settings-title">模型推理参数 / INFERENCE SETTINGS</div>

            <div className="setting-line">
              <span>置信度阈值 CONF</span><strong>{conf.toFixed(2)}</strong>
            </div>
            <Slider min={0.05} max={0.95} step={0.05} value={conf} onChange={setConf} />

            <div className="setting-line">
              <span>交并比阈值 IoU</span><strong>{iou.toFixed(2)}</strong>
            </div>
            <Slider min={0.1} max={0.9} step={0.05} value={iou} onChange={setIou} />

            <div className="setting-line">
              <span>模型输入尺寸 IMGSZ</span>
              <InputNumber min={320} max={1280} step={32} value={imgsz} onChange={(v) => setImgsz(v || 640)} />
            </div>

            <Space className="action-row" size={10}>
              <Button type="primary" icon={<PlayCircleOutlined />} onClick={run} loading={busy} disabled={!file}>
                开始检测
              </Button>
              <Button icon={<ReloadOutlined />} onClick={reset}>清空任务</Button>
            </Space>
            <div className="config-footnote">
              <span className="status-dot online" /> 参数将在本次推理任务中生效
            </div>
          </Card>
        </Col>

        <Col xs={24} xl={15}>
          <Card
            title={<Space><ScanOutlined />图像分析工作区</Space>}
            className="panel-card"
            extra={<span className="card-index">VISION / 02</span>}
          >
            <Spin spinning={busy} tip="YOLO26 正在执行图像推理...">
              <Row gutter={[12, 12]}>
                <Col xs={24} md={12}>
                  <div className="image-panel-title">01 / INPUT IMAGE · 待检测原图</div>
                  <div className="image-stage">
                    {preview
                      ? <Image src={preview} alt="待检测原图" />
                      : <div className="image-placeholder">WAITING FOR INPUT IMAGE</div>}
                  </div>
                </Col>
                <Col xs={24} md={12}>
                  <div className="image-panel-title">02 / AI OUTPUT · 模型检测结果</div>
                  <div className="image-stage">
                    {result
                      ? <Image src={result.result_image_url} alt="检测结果图" />
                      : <div className="image-placeholder">ANALYSIS RESULT WILL APPEAR HERE</div>}
                  </div>
                </Col>
              </Row>
            </Spin>

            {result && (
              <>
                <Alert
                  className="result-alert"
                  type="success"
                  showIcon
                  message="检测任务完成 / INSPECTION COMPLETED"
                  description={`识别到 ${result.total_defects} 个缺陷 · 推理耗时 ${Number(result.inference_ms).toFixed(2)} ms · 计算设备：${result.device}`}
                />
                <Descriptions bordered size="small" column={{ xs: 1, sm: 2 }} className="result-desc">
                  <Descriptions.Item label="任务编号">{result.id}</Descriptions.Item>
                  <Descriptions.Item label="样本文件">{result.filename}</Descriptions.Item>
                  <Descriptions.Item label="缺陷总数">
                    <strong className="danger-text">{result.total_defects}</strong>
                  </Descriptions.Item>
                  <Descriptions.Item label="推理耗时">
                    {Number(result.inference_ms).toFixed(2)} ms
                  </Descriptions.Item>
                </Descriptions>

                <div className="defect-title">缺陷明细 / DEFECT CLASSIFICATION</div>
                {result.detections?.length ? (
                  <div className="defect-list">
                    {result.detections.map((d, i) => (
                      <div className="defect-item" key={`${d.class_name}-${i}`}>
                        <div>
                          <Tag color="error">{labels[d.class_name] || d.class_name}</Tag>
                          <span className="defect-en">{d.class_name}</span>
                        </div>
                        <strong>{(Number(d.confidence) * 100).toFixed(2)}%</strong>
                        <span className="bbox-text">
                          BBOX: {d.bbox?.map((v) => Number(v).toFixed(1)).join(', ')}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <Alert type="info" showIcon message="未检测到超过当前置信度阈值的缺陷" />
                )}
              </>
            )}
          </Card>
        </Col>
      </Row>
    </div>
  )
}
