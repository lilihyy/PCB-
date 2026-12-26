import React, { useEffect, useState } from 'react'
import { Layout, Menu, Typography, Tag, Space, Button } from 'antd'
import {
  AppstoreOutlined,
  ScanOutlined,
  DatabaseOutlined,
  RadarChartOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
  ApiOutlined,
  DashboardOutlined,
  SafetyCertificateOutlined,
} from '@ant-design/icons'
import { Routes, Route, useLocation, useNavigate } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import Detection from './pages/Detection'
import Records from './pages/Records'
import { getHealth } from './api'

const { Header, Sider, Content } = Layout

export default function App() {
  const [collapsed, setCollapsed] = useState(false)
  const [apiOnline, setApiOnline] = useState(false)
  const [clock, setClock] = useState(new Date())
  const location = useLocation()
  const navigate = useNavigate()

  useEffect(() => {
    let alive = true
    const check = async () => {
      try {
        const res = await getHealth()
        if (alive) setApiOnline(res.data?.code === 200)
      } catch {
        if (alive) setApiOnline(false)
      }
    }
    check()
    const timer = window.setInterval(check, 15000)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  const selected = location.pathname === '/detection'
    ? 'detection'
    : location.pathname === '/records'
      ? 'records'
      : 'dashboard'

  const pageTitle = selected === 'dashboard'
    ? '运行总览'
    : selected === 'detection'
      ? '视觉检测中心'
      : '检测数据记录'

  return (
    <Layout className="app-shell">
      <Sider
        trigger={null}
        collapsible
        collapsed={collapsed}
        width={248}
        collapsedWidth={76}
        className="sidebar"
      >
        <div className="brand">
          <div className="brand-mark"><RadarChartOutlined /></div>
          {!collapsed && (
            <div className="brand-copy">
              <div className="brand-title">PCB-VISION</div>
              <div className="brand-sub">MACHINE VISION SYSTEM</div>
            </div>
          )}
        </div>

        {!collapsed && <div className="nav-caption">系统导航 / NAVIGATION</div>}
        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[selected]}
          onClick={({ key }) => navigate(key === 'dashboard' ? '/' : `/${key}`)}
          items={[
            { key: 'dashboard', icon: <AppstoreOutlined />, label: '运行总览' },
            { key: 'detection', icon: <ScanOutlined />, label: '视觉检测' },
            { key: 'records', icon: <DatabaseOutlined />, label: '检测记录' },
          ]}
        />

        <div className="sidebar-bottom">
          <div className="sidebar-module">
            <div className="module-icon"><SafetyCertificateOutlined /></div>
            {!collapsed && (
              <div className="module-copy">
                <div className="module-title">AI INSPECTION</div>
                <div className="module-desc">YOLO26 推理引擎</div>
              </div>
            )}
          </div>
          <div className="sidebar-status">
            <span className={`status-dot ${apiOnline ? 'online' : 'offline'}`} />
            {!collapsed && <span>{apiOnline ? '检测服务运行正常' : '检测服务连接中断'}</span>}
          </div>
          {!collapsed && <div className="sidebar-version">SYSTEM VERSION&nbsp; 1.0.0</div>}
        </div>
      </Sider>

      <Layout className="workspace">
        <Header className="topbar">
          <div className="topbar-left">
            <Button
              type="text"
              className="collapse-btn"
              icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
              onClick={() => setCollapsed(!collapsed)}
            />
            <div className="topbar-heading">
              <div className="breadcrumb-line">PCB-VISION <span>/</span> CONTROL CENTER</div>
              <Typography.Text className="topbar-title">{pageTitle}</Typography.Text>
            </div>
          </div>

          <Space size={18} className="topbar-right">
            <div className="system-clock">
              <div className="clock-label">LOCAL SYSTEM TIME</div>
              <div className="clock-value">{clock.toLocaleTimeString('zh-CN', { hour12: false })}</div>
            </div>
            <div className="api-indicator">
              <span className={`status-dot ${apiOnline ? 'online' : 'offline'}`} />
              <span>{apiOnline ? 'API ONLINE' : 'API OFFLINE'}</span>
            </div>
            <Tag className="system-tag" icon={<DashboardOutlined />}>工业视觉平台</Tag>
          </Space>
        </Header>

        <Content className="main-content">
          <div className="content-topline">
            <span className="topline-mark" />
            <span>INTELLIGENT PCB QUALITY INSPECTION</span>
            <span className="topline-line" />
            <span className="topline-state">SYSTEM {apiOnline ? 'READY' : 'STANDBY'}</span>
          </div>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/detection" element={<Detection />} />
            <Route path="/records" element={<Records />} />
            <Route path="*" element={<Dashboard />} />
          </Routes>
          <footer className="app-footer">
            <span>PCB-VISION INDUSTRIAL INSPECTION TERMINAL</span>
            <span>AI POWERED · PRECISION · RELIABILITY</span>
          </footer>
        </Content>
      </Layout>
    </Layout>
  )
}
