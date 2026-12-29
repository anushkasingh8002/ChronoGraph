
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export interface ChatEvent {
  timestamp: string
  person: string
  person_type: string | null
  relation: string
  technology: string
  technology_type: string | null
  source_id: string
}

export interface GraphNode {
  id: string
  label: string
  type: string
}

export interface GraphEdge {
  source: string
  target: string
  relation: string
  timestamp: string
  source_id: string | null
}

export interface ChatResponse {
  answer: string
  events: ChatEvent[]
  graph: {
    nodes: GraphNode[]
    edges: GraphEdge[]
  }
  citations: string[]
  invalid_citations: string[]
}

export interface HealthResponse {
  status: string
  neo4j: string
  detail?: string | null
}

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
  })

  if (!response.ok) {
    let message = `API error: ${response.status}`

    try {
      const error = await response.json()
      message = error.detail || message
    } catch {
      // Keep the default error message.
    }

    throw new Error(message)
  }

  return response.json() as Promise<T>
}

export function checkHealth() {
  return request<HealthResponse>('/health')
}

export function investigate(question: string, sessionId: string) {
  return request<ChatResponse>('/chat', {
    method: 'POST',
    body: JSON.stringify({
      question,
      session_id: sessionId,
    }),
  })
}
