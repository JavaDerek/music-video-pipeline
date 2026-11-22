# Data model and evidence boundary

Existing AbletonError remains the refusal type; existing Marker/MarkerTrack and
AbletonLocatorSource signatures remain unchanged. A supplied tempo_bpm may
override a successfully read constant tempo, never an error reading the tempo.
`tempo_bpm` and file BPM must be positive, finite numbers; Locator beat positions
must be finite and nonnegative. Conversion must not yield nonfinite seconds.

Future TempoEvent, TempoMap and beat/seconds Locator interfaces remain unbuilt.
Their schema and interpolation constraints cannot be finalised before T124-1/2.
No placeholder implementation is created for blocked stories.
