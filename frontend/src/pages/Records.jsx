import React, { useEffect, useState } from 'react'
import { Button, Card, Image, message, Space, Table, Tag, Typography, Modal, Descriptions } from 'antd'
import { ReloadOutlined, EyeOutlined } from '@ant-design/icons'
import { getRecords } from '../api'

export default function Records() {
  const [rows, setRows] = useState([])
  const [loading, setLoading] = useState(false)
  const [current, setCurrent] = useState(null)

  const load = async () => {
    setLoading(true)
    try {
      const res = await getRecords(200)
      setRows(Array.isArray(res.data?.data) ? res.data.data : [])
    } catch (e) {
      message.error(e.response?.data?.message || '读取检测记录失败，请确认后端服务正常')
    } finally { setLoading(false) }
  }
  useEffect(() => { load() }, [])

  const columns = [
    { title: '检测图片', dataIndex: 'filename', key: 'filename', ellipsis: true },
    { title: '缺陷数量', dataIndex: 'total_defects', key: 'total_defects', width: 110, render: v => <Tag color={Number(v) ? 'error' : 'success'}>{v ?? 0}</Tag> },
    { title: '推理耗时', dataIndex: 'inference_ms', key: 'inference_ms', width: 130, render: v => `${Number(v || 0).toFixed(2)} ms` },
    { title: '设备', dataIndex: 'device', key: 'device', width: 90, render: v => <Tag color="blue">{v || '-'}</Tag> },
    { title: '检测时间', dataIndex: 'created_at', key: 'created_at', width: 180, render: v => v ? v.replace('T', ' ') : '-' },
    { title: '操作', key: 'action', width: 100, render: (_, r) => <Button type="link" icon={<EyeOutlined />} onClick={() => setCurrent(r)}>详情</Button> }
  ]

  return <div className="page-wrap">
    <div className="page-heading"><div><Typography.Title level={3}>检测记录</Typography.Title><Typography.Text type="secondary">查看历史图片检测任务与识别详情</Typography.Text></div><Button icon={<ReloadOutlined />} onClick={load}>刷新记录</Button></div>
    <Card className="panel-card" title={`历史检测记录（${rows.length}）`}>
      <Table rowKey={r => r.id} columns={columns} dataSource={rows} loading={loading} pagination={{ pageSize: 10, showSizeChanger: true, pageSizeOptions: [10, 20, 50] }} scroll={{ x: 850 }} locale={{ emptyText: '暂无检测记录，请先执行图片检测' }} />
    </Card>
    <Modal title="检测记录详情" open={!!current} onCancel={() => setCurrent(null)} footer={<Button onClick={() => setCurrent(null)}>关闭</Button>} width={760}>
      {current && <>
        <Descriptions bordered size="small" column={2}>
          <Descriptions.Item label="图片名称">{current.filename}</Descriptions.Item>
          <Descriptions.Item label="缺陷数量">{current.total_defects}</Descriptions.Item>
          <Descriptions.Item label="推理耗时">{Number(current.inference_ms || 0).toFixed(2)} ms</Descriptions.Item>
          <Descriptions.Item label="检测设备">{current.device}</Descriptions.Item>
          <Descriptions.Item label="检测时间" span={2}>{current.created_at}</Descriptions.Item>
        </Descriptions>
        <div className="modal-images">
          <div><div className="image-panel-title">原图</div><Image src={current.image_url} /></div>
          <div><div className="image-panel-title">检测结果</div><Image src={current.result_image_url} /></div>
        </div>
        <h4>缺陷列表</h4>
        {(current.detections || []).length ? current.detections.map((d, i) => <div className="modal-defect" key={i}>
          <Tag color="red">{d.class_name}</Tag>置信度：{(Number(d.confidence) * 100).toFixed(2)}%
        </div>) : <span>未检测到缺陷</span>}
      </>}
    </Modal>
  </div>
}
