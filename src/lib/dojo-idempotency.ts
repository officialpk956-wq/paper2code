export type PendingSubmission = { payload: string; key: string };

export function submissionIdentity(previous: PendingSubmission | null, payload: unknown, newKey: () => string = () => crypto.randomUUID()): PendingSubmission {
  const signature = JSON.stringify(payload);
  return previous?.payload === signature ? previous : { payload: signature, key: newKey() };
}
