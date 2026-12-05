import { LeapLoader } from '@/components/anim/LeapLoader';

export default function Loading() {
  return (
    <div className="flex min-h-[60vh] items-center justify-center">
      <LeapLoader />
    </div>
  );
}
