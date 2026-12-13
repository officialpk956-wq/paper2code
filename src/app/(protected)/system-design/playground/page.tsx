import Playground from "@/components/system-design/playground/Playground";
import type { Metadata } from "next";
export const metadata: Metadata = {
  title: "System Design Playground | paper2code",
  description: "Explore 30 interactive system design experiments.",
};
export default function PlaygroundPage() {
  return <Playground />;
}
