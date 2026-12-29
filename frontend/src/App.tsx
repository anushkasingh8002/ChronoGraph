import { useState } from 'react'
import { investigate, type ChatResponse } from './services/api'
import {
  Activity,
  ArrowUpRight,
  Bell,
  BrainCircuit,
  CalendarDays,
  ChevronDown,
  Clock3,
  FileText,
  GitBranch,
  GitCommitHorizontal,
  Layers3,
  Network,
  Search,
  Send,
  ShieldCheck,
  Sparkles,
  Workflow,
} from 'lucide-react'

const navigation = [
  { label: 'Overview', icon: Layers3 },
  { label: 'Investigate', icon: Search },
  { label: 'Timeline', icon: Clock3 },
  { label: 'Knowledge Graph', icon: Network },
  { label: 'Sources', icon: FileText },
]

const metrics = [
  { label: 'Connected sources', value: '03', detail: 'Slack · GitHub · Jira', icon: Workflow },
  { label: 'Events indexed', value: '1,284', detail: 'Demo dataset', icon: GitCommitHorizontal },
  { label: 'Entities discovered', value: '346', detail: 'People, projects & systems', icon: BrainCircuit },
  { label: 'Time span covered', value: '18 mo', detail: 'Jan 2023 – Jun 2024', icon: CalendarDays },
]

const activities = [
  { date: 'JUN 18, 2024', title: 'Database migration decision', source: 'GitHub · PR #284', type: 'Decision' },
  { date: 'JUN 12, 2024', title: 'Infrastructure cost discussion', source: 'Slack · #engineering', type: 'Discussion' },
  { date: 'MAY 29, 2024', title: 'Migration task created', source: 'Jira · INFRA-142', type: 'Task' },
  { date: 'MAY 21, 2024', title: 'Cloud architecture proposal', source: 'GitHub · PR #261', type: 'Proposal' },
]

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [query, setQuery] = useState('')
  const [submittedQuery, setSubmittedQuery] = useState('')
  const [chatResponse, setChatResponse] = useState<ChatResponse | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [apiError, setApiError] = useState('')
  const [sessionId] = useState(() => crypto.randomUUID())

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const question = query.trim()
    if (!question || isLoading) return

    setSubmittedQuery(question)
    setActivePage('Investigate')
    setIsLoading(true)
    setApiError('')
    setChatResponse(null)

    try {
      const response = await investigate(question, sessionId)
      setChatResponse(response)
    } catch (error) {
      setApiError(
        error instanceof Error
          ? error.message
          : 'Unable to connect to ChronoGraph backend.',
      )
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-[#080b12] text-slate-200">
      <aside className="fixed inset-y-0 left-0 z-20 hidden w-64 flex-col border-r border-white/[0.07] bg-[#0b0f18] lg:flex">
        <div className="flex h-[76px] items-center gap-3 border-b border-white/[0.07] px-6">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-500/15 text-blue-400">
            <BrainCircuit size={21} />
          </div>
          <div>
            <h1 className="text-[16px] font-semibold tracking-wide text-white">ChronoGraph</h1>
            <p className="text-[10px] tracking-[0.19em] text-slate-500">TEMPORAL INTELLIGENCE</p>
          </div>
        </div>

        <div className="px-4 pt-7">
          <p className="mb-3 px-3 text-[10px] font-semibold tracking-[0.18em] text-slate-600">WORKSPACE</p>
          <div className="mb-7 flex items-center justify-between rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-3">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-500/15 text-xs font-semibold text-violet-300">E</div>
              <div>
                <p className="text-xs font-medium text-slate-200">Enterprise Demo</p>
                <p className="mt-0.5 text-[10px] text-slate-500">Demo environment</p>
              </div>
            </div>
            <ChevronDown size={14} className="text-slate-500" />
          </div>

          <p className="mb-3 px-3 text-[10px] font-semibold tracking-[0.18em] text-slate-600">ANALYSIS</p>
          <nav className="space-y-1">
            {navigation.map(({ label, icon: Icon }) => (
              <button
                key={label}
                onClick={() => setActivePage(label)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-3 text-left text-[13px] transition ${
                  activePage === label
                    ? 'border border-blue-400/15 bg-blue-500/10 font-medium text-blue-300'
                    : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
                }`}
              >
                <Icon size={17} />
                {label}
                {label === 'Investigate' && (
                  <span className="ml-auto rounded-md bg-white/[0.06] px-2 py-0.5 text-[10px] text-slate-500">AI</span>
                )}
              </button>
            ))}
          </nav>
        </div>

        <div className="mt-auto border-t border-white/[0.07] p-4">
          <div className="rounded-xl border border-emerald-400/10 bg-emerald-400/[0.04] p-3">
            <div className="flex items-center gap-2 text-xs font-medium text-emerald-300">
              <ShieldCheck size={15} /> API integration added
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
              Investigation requests use the FastAPI endpoint. Live results require an available backend and database.
            </p>
          </div>
          <div className="mt-4 flex items-center gap-3 px-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-slate-700 text-xs font-semibold text-white">AS</div>
            <div>
              <p className="text-xs font-medium text-slate-300">Workspace member</p>
              <p className="text-[10px] text-slate-500">Research workspace</p>
            </div>
          </div>
        </div>
      </aside>

      <main className="min-h-screen lg:ml-64">
        <header className="sticky top-0 z-10 flex h-[76px] items-center justify-between border-b border-white/[0.07] bg-[#080b12]/90 px-5 backdrop-blur-xl md:px-9">
          <div>
            <p className="text-[11px] text-slate-500">Workspace / <span className="text-slate-300">{activePage}</span></p>
            <h2 className="mt-1 text-sm font-semibold text-white">{activePage}</h2>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2 rounded-lg border border-white/[0.08] bg-white/[0.025] px-3 py-2 text-[11px] text-slate-500 sm:flex">
              <Search size={13} /> Search workspace <kbd className="ml-5 rounded border border-white/10 px-1.5 py-0.5">⌘ K</kbd>
            </div>
            <button className="rounded-lg border border-white/[0.08] p-2.5 text-slate-400 hover:bg-white/[0.05]">
              <Bell size={16} />
            </button>
            <div className="hidden h-8 w-8 items-center justify-center rounded-full border border-white/10 bg-slate-800 text-[11px] font-semibold sm:flex">AS</div>
          </div>
        </header>

        <div className="mx-auto max-w-[1500px] px-5 py-8 md:px-9 md:py-10">
          <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="mb-3 flex items-center gap-2 text-[10px] font-semibold tracking-[0.18em] text-blue-400">
                <Sparkles size={13} /> TEMPORAL GRAPH INTELLIGENCE
              </div>
              <h1 className="text-2xl font-semibold tracking-tight text-white md:text-[30px]">
                Enterprise intelligence, <span className="text-slate-500">over time.</span>
              </h1>
              <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-400">
                Trace decisions, uncover relationships, and investigate how events connect across your enterprise history.
              </p>
            </div>
            <div className="rounded-lg border border-amber-400/15 bg-amber-400/[0.05] px-3 py-2 text-[11px] text-amber-300">
              Sample dataset · Not live data
            </div>
          </div>

          <section className="relative mb-8 overflow-hidden rounded-2xl border border-blue-400/15 bg-gradient-to-br from-[#111d35] via-[#101827] to-[#11121d] p-5 md:p-7">
            <div className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-blue-500/[0.10] blur-3xl" />
            <div className="relative">
              <div className="mb-3 flex items-center gap-2 text-xs font-medium text-blue-300">
                <BrainCircuit size={16} /> ASK YOUR ENTERPRISE HISTORY
              </div>
              <h3 className="mb-2 text-lg font-semibold text-white md:text-xl">What are you trying to uncover?</h3>
              <p className="mb-5 text-xs text-slate-400">Ask questions about decisions, people, projects, and events across time.</p>
              <form onSubmit={handleSubmit} className="flex flex-col gap-3 rounded-xl border border-white/10 bg-[#080d18]/80 p-2 sm:flex-row">
                <input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="e.g. Why did we migrate from AWS to GCP?"
                  className="min-w-0 flex-1 bg-transparent px-3 py-3 text-sm text-white outline-none placeholder:text-slate-600"
                />
                <button
                  type="submit"
                  disabled={!query.trim() || isLoading}
                  className="flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-3 text-xs font-semibold text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isLoading ? 'Investigating...' : 'Investigate'} <Send size={14} />
                </button>
              </form>
              <div className="mt-4 flex flex-wrap gap-2">
                {['Who approved the migration?', 'Show the decision timeline', 'What changed after the incident?'].map((suggestion) => (
                  <button key={suggestion} onClick={() => setQuery(suggestion)} className="rounded-full border border-white/[0.09] px-3 py-1.5 text-[10px] text-slate-400 transition hover:border-blue-400/30 hover:text-blue-300">
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          </section>

          {submittedQuery && activePage === 'Investigate' && (
            <section className="mb-8 space-y-4">
              <div className="rounded-xl border border-blue-400/20 bg-blue-500/[0.05] p-5">
                <p className="text-[10px] font-semibold tracking-widest text-blue-300">
                  CURRENT INVESTIGATION
                </p>
                <p className="mt-2 text-sm text-white">{submittedQuery}</p>
              </div>

              {isLoading && (
                <div className="flex items-center gap-3 rounded-xl border border-white/10 bg-[#0d121d] p-6 text-sm text-slate-300">
                  <span className="h-5 w-5 animate-spin rounded-full border-2 border-blue-400 border-t-transparent" />
                  ChronoGraph is analysing temporal evidence...
                </div>
              )}

              {apiError && (
                <div className="rounded-xl border border-red-400/20 bg-red-500/[0.06] p-5">
                  <p className="text-sm font-semibold text-red-300">
                    Investigation failed
                  </p>
                  <p className="mt-2 text-sm text-red-200/80">{apiError}</p>
                </div>
              )}

              {chatResponse && (
                <>
                  <div className="rounded-xl border border-emerald-400/20 bg-emerald-500/[0.04] p-5">
                    <div className="mb-3 flex items-center gap-2">
                      <BrainCircuit size={17} className="text-emerald-300" />
                      <h3 className="text-sm font-semibold text-white">
                        AI Investigation Report
                      </h3>
                    </div>
                    <p className="whitespace-pre-wrap text-sm leading-7 text-slate-300">
                      {chatResponse.answer}
                    </p>
                  </div>

                  <div className="grid gap-4 sm:grid-cols-3">
                    <div className="rounded-xl border border-white/10 bg-[#0d121d] p-4">
                      <p className="text-xs text-slate-400">Timeline events</p>
                      <p className="mt-2 text-2xl font-semibold text-white">
                        {chatResponse.events.length}
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/10 bg-[#0d121d] p-4">
                      <p className="text-xs text-slate-400">Graph entities</p>
                      <p className="mt-2 text-2xl font-semibold text-white">
                        {chatResponse.graph.nodes.length}
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/10 bg-[#0d121d] p-4">
                      <p className="text-xs text-slate-400">Relationships</p>
                      <p className="mt-2 text-2xl font-semibold text-white">
                        {chatResponse.graph.edges.length}
                      </p>
                    </div>
                  </div>

                  <div className="rounded-xl border border-white/10 bg-[#0d121d] p-5">
                    <h3 className="mb-4 text-sm font-semibold text-white">
                      Chronological Evidence
                    </h3>
                    {chatResponse.events.length === 0 ? (
                      <p className="text-sm text-slate-400">
                        No matching events were found in the connected knowledge base.
                      </p>
                    ) : (
                      <div className="space-y-4">
                        {chatResponse.events.map((item, index) => (
                          <div key={`${item.source_id}-${index}`} className="border-l-2 border-blue-400/40 pl-4">
                            <p className="text-xs text-blue-300">{item.timestamp}</p>
                            <p className="mt-1 text-sm text-white">
                              {item.person} — {item.relation} — {item.technology}
                            </p>
                            <p className="mt-1 text-xs text-slate-500">
                              Source: {item.source_id}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="rounded-xl border border-white/10 bg-[#0d121d] p-5">
                    <h3 className="mb-3 text-sm font-semibold text-white">
                      Source Citations
                    </h3>
                    {chatResponse.citations.length === 0 ? (
                      <p className="text-xs text-slate-400">
                        No citations returned for this investigation.
                      </p>
                    ) : (
                      <div className="flex flex-wrap gap-2">
                        {chatResponse.citations.map((citation) => (
                          <span key={citation} className="rounded-md border border-blue-400/20 bg-blue-500/10 px-3 py-1.5 text-xs text-blue-200">
                            {citation}
                          </span>
                        ))}
                      </div>
                    )}
                    {chatResponse.invalid_citations.length > 0 && (
                      <p className="mt-3 text-xs text-amber-300">
                        Some citations could not be validated: {chatResponse.invalid_citations.join(', ')}
                      </p>
                    )}
                  </div>
                </>
              )}
            </section>
          )}

          <section className="mb-9 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {metrics.map(({ label, value, detail, icon: Icon }) => (
              <div key={label} className="rounded-xl border border-white/[0.07] bg-[#0d121d] p-5 transition hover:border-white/[0.13]">
                <div className="mb-5 flex items-center justify-between">
                  <span className="text-xs text-slate-400">{label}</span>
                  <div className="rounded-lg bg-blue-500/10 p-2 text-blue-300"><Icon size={16} /></div>
                </div>
                <p className="text-[27px] font-semibold tracking-tight text-white">{value}</p>
                <p className="mt-1 text-[11px] text-slate-500">{detail}</p>
              </div>
            ))}
          </section>

          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white">Investigation workspace</h3>
              <p className="mt-1 text-xs text-slate-500">Explore patterns across connected enterprise sources.</p>
            </div>
            <button onClick={() => setActivePage('Knowledge Graph')} className="flex items-center gap-1 text-xs text-blue-300 hover:text-blue-200">
              Explore graph <ArrowUpRight size={14} />
            </button>
          </div>

          <section className="mb-8 grid gap-4 xl:grid-cols-[1.4fr_1fr]">
            <div className="rounded-xl border border-white/[0.07] bg-[#0d121d] p-5 md:p-6">
              <div className="mb-6 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">Temporal activity</h3>
                  <p className="mt-1 text-[11px] text-slate-500">Illustrative event distribution · 2023–2024</p>
                </div>
                <Activity size={17} className="text-slate-500" />
              </div>
              <div className="flex h-40 items-end gap-2 border-b border-l border-white/[0.08] px-3 pb-0 pt-3">
                {[34, 52, 43, 70, 48, 82, 57, 91, 65, 74, 49, 86, 60, 96, 69, 78, 53, 88, 63, 73, 45, 82, 57, 94].map((height, index) => (
                  <div key={index} className="group relative flex h-full flex-1 items-end">
                    <div style={{ height: `${height}%` }} className="w-full rounded-t-sm bg-gradient-to-t from-blue-700/50 to-blue-400/90 opacity-75 transition group-hover:opacity-100" />
                  </div>
                ))}
              </div>
              <div className="mt-3 flex justify-between pl-2 text-[10px] text-slate-600">
                <span>JAN '23</span><span>JUN '23</span><span>DEC '23</span><span>JUN '24</span>
              </div>
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-[#0d121d] p-5 md:p-6">
              <div className="mb-5 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">Source ecosystem</h3>
                  <p className="mt-1 text-[11px] text-slate-500">Configured demo connectors</p>
                </div>
                <GitBranch size={17} className="text-slate-500" />
              </div>
              {[
                { name: 'Slack', desc: 'Messages & discussions', color: 'bg-violet-400', letters: 'S' },
                { name: 'GitHub', desc: 'Commits & pull requests', color: 'bg-slate-300', letters: 'G' },
                { name: 'Jira', desc: 'Issues & project updates', color: 'bg-blue-400', letters: 'J' },
              ].map((source) => (
                <div key={source.name} className="flex items-center gap-3 border-b border-white/[0.05] py-3 last:border-0">
                  <div className={`flex h-9 w-9 items-center justify-center rounded-lg ${source.color} text-xs font-bold text-slate-950`}>{source.letters}</div>
                  <div className="flex-1">
                    <p className="text-xs font-medium text-slate-200">{source.name}</p>
                    <p className="mt-1 text-[10px] text-slate-500">{source.desc}</p>
                  </div>
                  <span className="rounded-full bg-amber-400/[0.08] px-2 py-1 text-[9px] text-amber-300">Demo</span>
                </div>
              ))}
            </div>
          </section>

          <section className="rounded-xl border border-white/[0.07] bg-[#0d121d] p-5 md:p-6">
            <div className="mb-5 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-white">Recent enterprise events</h3>
                <p className="mt-1 text-[11px] text-slate-500">Sample records from the demonstration dataset</p>
              </div>
              <button onClick={() => setActivePage('Timeline')} className="text-xs text-blue-300 hover:text-blue-200">View timeline</button>
            </div>
            <div className="space-y-1">
              {activities.map((item) => (
                <div key={item.title} className="flex flex-wrap items-center gap-3 rounded-lg px-2 py-3 transition hover:bg-white/[0.025] md:flex-nowrap">
                  <div className="w-28 shrink-0 text-[10px] font-medium tracking-wide text-slate-500">{item.date}</div>
                  <div className="min-w-0 flex-1">
                    <p className="text-xs font-medium text-slate-200">{item.title}</p>
                    <p className="mt-1 text-[10px] text-slate-500">{item.source}</p>
                  </div>
                  <span className="rounded-md border border-white/[0.08] px-2 py-1 text-[10px] text-slate-400">{item.type}</span>
                </div>
              ))}
            </div>
          </section>

          <footer className="mt-8 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-5 text-[10px] text-slate-600">
            <span>ChronoGraph · Temporal GraphRAG for Enterprise Forensics</span>
            <span className="flex items-center gap-1.5"><ShieldCheck size={12} /> API integrated · Live results require backend and Neo4j</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App