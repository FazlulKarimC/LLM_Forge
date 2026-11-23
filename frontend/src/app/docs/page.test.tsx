import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import DocsPage from "./page";

vi.mock("@/components/public-header", () => ({ PublicHeader: () => <header>LLMForge</header> }));
vi.mock("@/components/public-footer", () => ({ PublicFooter: () => <footer /> }));
vi.mock("@/components/deployment-info", () => ({ DeploymentInfo: () => <div>Deployment identity</div> }));

afterEach(cleanup);

it("documents local SDK summaries and per-case submissions with section anchors", () => {
  const { container } = render(<DocsPage />);
  expect(container.querySelector("#sdk")).toBeInTheDocument();
  expect(container.querySelector("#demo")).toBeInTheDocument();
  expect(screen.getByText(/LLMFORGE_URL=https:/)).toHaveTextContent("LLMFORGE_URL=http://localhost:8000/api/v1");
  expect(screen.getByLabelText("Local SDK example")).toHaveTextContent("forge.evaluate_local");
  expect(screen.getAllByText(/submit_evaluation/).length).toBeGreaterThan(0);
});
