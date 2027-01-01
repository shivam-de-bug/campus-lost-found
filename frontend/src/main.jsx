import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles/icons.css'
import './styles/colors.css'
import './index.css'
import './utils/theme'
import './utils/useInstall' // early, or the browser's install offer is missed
import App from './App.jsx'
import './utils/newVersion'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
