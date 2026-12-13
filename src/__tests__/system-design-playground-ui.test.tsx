import { render, screen, fireEvent } from "@testing-library/react";
import { expect, it } from "vitest";
import Playground from "@/components/system-design/playground/Playground";
it("filters, opens, changes and returns from an experiment", () => {
  render(<Playground />);
  expect(
    screen.getByRole("heading", { name: "Explore experiments" })
  ).toBeInTheDocument();
  fireEvent.change(screen.getByRole("textbox", { name: "Search labs" }), {
    target: { value: "Quorums" },
  });
  fireEvent.click(screen.getByRole("button", { name: /LAB 05/ }));
  expect(screen.getByRole("heading", { name: "Quorums" })).toBeInTheDocument();
  fireEvent.change(screen.getAllByRole("slider")[0], {
    target: { value: "3" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Reset experiment" }));
  expect(screen.getAllByRole("slider")[0]).toHaveValue("2");
  fireEvent.click(screen.getByRole("button", { name: "All experiments" }));
  expect(
    screen.getByRole("heading", { name: "Explore experiments" })
  ).toBeInTheDocument();
});
