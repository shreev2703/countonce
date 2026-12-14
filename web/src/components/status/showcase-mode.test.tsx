import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ShowcaseMode } from "./showcase-mode";

describe("ShowcaseMode", () => {
  it("explains a deployment with no worker and how to attach one", () => {
    render(<ShowcaseMode reason="not_configured" headingLevel={1} testId="new-showcase" />);
    const root = screen.getByTestId("new-showcase");
    expect(root).toHaveAttribute("data-reason", "not_configured");
    expect(screen.getByRole("heading", { level: 1, name: "No GPU worker is attached" })).toBeInTheDocument();
    expect(root).toHaveTextContent("modal deploy deploy/modal_worker.py");
    expect(root).toHaveTextContent("-f docker/worker.Dockerfile");
    expect(root).toHaveTextContent("NEXT_PUBLIC_WORKER_URL");
    expect(root).toHaveTextContent("NEXT_PUBLIC_UPLOADS_ENABLED=1");
    // Nothing is polling in this state, so it does not promise a re-check.
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.getByRole("link", { name: "Open the 3D workbench" })).toHaveAttribute("href", "/demo/fruitnerf-tree-01");
  });

  it("says a configured backend is not answering and that the page checks again", () => {
    render(<ShowcaseMode reason="unreachable" />);
    expect(screen.getByRole("heading", { level: 2, name: "The GPU backend is not answering" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("checks again every 30 seconds");
    expect(screen.getByTestId("showcase-mode")).not.toHaveTextContent(/502|error/i);
  });
});
