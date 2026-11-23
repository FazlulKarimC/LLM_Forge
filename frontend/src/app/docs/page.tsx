import type { Metadata } from "next";
import { PublicHeader } from "@/components/public-header";
import { PublicFooter } from "@/components/public-footer";
import { DeploymentInfo } from "@/components/deployment-info";
import { SdkEvaluationGuide } from "@/components/sdk-evaluation-guide";

export const metadata: Metadata = {
  title: "Guide | LLMForge",
  description: "Manage prompt releases and track local SDK evaluations.",
};

export default function DocsPage() {
  return (
    <div className="public-shell">
      <PublicHeader />
      <main className="page-width px-4 py-10 space-y-6">
        <h1 className="text-3xl font-semibold">Prompts and local evaluations</h1>
        <p>
          Save immutable prompt versions, run heavy evaluations in your application or CI, upload summary or per-case results to PostgreSQL, and explicitly assign staging or production releases. Benchmarks remain a separate reasoning workflow.
        </p>
        <section id="sdk" className="panel p-5 space-y-3">
          <h2 className="font-semibold">Configure the SDK</h2>
          <p>
            Install from <code>sdk/python</code> in this repository; the SDK is not published to PyPI.
          </p>
          <pre className="code-panel overflow-auto">
            <code>
              {
                "python -m pip install -e ./sdk/python\nLLMFORGE_URL=https://faz-ai-llm-forge.hf.space/api/v1\nLLMFORGE_API_KEY=<project key from Settings>\n\n# For your own backend:\nLLMFORGE_URL=http://localhost:8000/api/v1"
              }
            </code>
          </pre>
          <p>
            Use the same Clerk application for frontend and backend when hosting your own instance. Project keys determine SDK project scope (<code>prompts:read</code>, <code>prompts:write</code>, <code>evaluations:read</code>, <code>evaluations:write</code>); provider credentials stay in your local application.
          </p>
        </section>
        <div id="demo">
          <SdkEvaluationGuide />
        </div>
        <section className="panel p-5 space-y-3">
          <h2 className="font-semibold">Summary reports vs. per-case submissions</h2>
          <p>
            <code>evaluate_local(...)</code> runs tasks and evaluator callbacks locally, writes the full report to <code>artifacts/evaluation.json</code>, and uploads content-free summary counts and SHA-256 dataset/scoring fingerprints.
          </p>
          <p>
            When you want case-by-case inspection and side-by-side comparisons in the dashboard, use <code>submit_evaluation(...)</code> to upload bounded per-case outputs, checks, latency, and token counts to PostgreSQL.
          </p>
          <p>
            The CLI <code>check</code> command gates a local JSON artifact in CI; incomplete runs or execution errors cannot pass a quality gate. Copy <code>docs/examples/evaluation-gate.yml</code> for a provider-free CI workflow.
          </p>
        </section>
        <DeploymentInfo />
      </main>
      <PublicFooter />
    </div>
  );
}
