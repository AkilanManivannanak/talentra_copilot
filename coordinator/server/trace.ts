import { type Attributes, type Span, SpanStatusCode, context, trace } from "@opentelemetry/api";
import type { SpanProcessor } from "@opentelemetry/sdk-trace";

const tracer = () => trace.getTracer("coordinator");

/** Run some work inside a span. Attributes hold ids, counts and outcomes, never message text or contact details. */
export function span<T>(name: string, attributes: Attributes, work: (s: Span) => Promise<T>): Promise<T> {
  return tracer().startActiveSpan(name, { attributes }, async (s) => {
    try {
      return await work(s);
    } catch (error) {
      s.setStatus({ code: SpanStatusCode.ERROR, message: (error as Error).name });
      throw error;
    } finally {
      s.end();
    }
  });
}
export const openSpan = (name: string, attributes: Attributes): Span => tracer().startSpan(name, { attributes });

/** Install the tracer with somewhere to send finished spans. Returns a function that flushes and removes it. */
export async function install(processor: SpanProcessor, service = "coordinator"): Promise<() => Promise<void>> {
  const [{ TracerProvider }, { AsyncLocalStorageContextManager }, { resourceFromAttributes }] = await Promise.all([
    import("@opentelemetry/sdk-trace"), import("@opentelemetry/context-async-hooks"), import("@opentelemetry/resources"),
  ]);
  const provider = new TracerProvider({ resource: resourceFromAttributes({ "service.name": service }), spanProcessors: [processor] });
  context.setGlobalContextManager(new AsyncLocalStorageContextManager().enable());
  trace.setGlobalTracerProvider(provider);
  return async () => { await provider.shutdown(); trace.disable(); context.disable(); };
}

/** Send traces to any OpenTelemetry collector. Does nothing until OTEL_EXPORTER_OTLP_ENDPOINT is set. */
export async function startTracing(env = process.env): Promise<() => Promise<void>> {
  if (!env.OTEL_EXPORTER_OTLP_ENDPOINT) return async () => {};
  const [{ BatchSpanProcessor }, { OTLPTraceExporter }] = await Promise.all([import("@opentelemetry/sdk-trace"), import("@opentelemetry/exporter-trace-otlp-http")]);
  return install(new BatchSpanProcessor({ exporter: new OTLPTraceExporter() }), env.OTEL_SERVICE_NAME);
}
