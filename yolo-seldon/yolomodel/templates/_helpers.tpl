{{- define "seldon.graph.node" -}}
name: {{ .name | toString | quote }}
{{- if .type }}
type: {{ .type }}
{{- end }}
{{- if .implementation }}
implementation: {{ .implementation }}
{{- end }}
{{- if .modelUri }}
modelUri: {{ .modelUri }}
{{- end }}
{{- if .envSecretRefName }}
envSecretRefName: {{ .envSecretRefName | toString | quote }}
{{- end }}
{{- if .endpoint }}
endpoint:
  type: {{ .endpoint.type }}
  {{- if .endpoint.serviceHost }}
  serviceHost: {{ .endpoint.serviceHost }}
  {{- end }}
  {{- if .endpoint.servicePort }}
  servicePort: {{ .endpoint.servicePort }}
  {{- end }}
  {{- if .endpoint.httpPort }}
  httpPort: {{ .endpoint.httpPort }}
  {{- end }}
  {{- if .endpoint.grpcPort }}
  grpcPort: {{ .endpoint.grpcPort }}
  {{- end }}
{{- end }}
{{- if .logger }}
logger:
  mode: {{ .logger.mode }}
  {{- if .logger.url }}
  url: {{ .logger.url }}
  {{- end }}
{{- end }}
{{- if .parameters }}
parameters:
  {{- range .parameters }}
  - name: {{ .name | toString | quote }}
    type: {{ .type }}
    value: {{ .value }}
  {{- end }}
{{- end }}
{{- if .methods }}
methods:
  {{- range .methods }}
  - {{ . }}
  {{- end }}
{{- end }}
{{- if .serviceAccountName }}
serviceAccountName: {{ .serviceAccountName | toString | quote }}
{{- end }}
{{- if .storageInitializerImage }}
storageInitializerImage: {{ .storageInitializerImage }}
{{- end }}
{{- if .children }}
children:
  {{- range $name, $ch := .children }}
  {{- with $ch }}
  - {{ include "seldon.graph.node" . | indent 4 | trim }}
  {{- end }}
  {{- end }}
{{- else }}
children: []
{{- end }}
{{- end -}}
{{- define "seldon.container" -}}
- name: {{ .name | toString | quote }}
  {{- if .image }}
  image: {{ .image }}
  {{- end }}
  {{- if .imagePullPolicy }}
  imagePullPolicy: {{ .imagePullPolicy }}
  {{- end }}
  {{- if .args }}
  args:
    {{- range .args }}
    - {{ . }}
    {{- end }}
  {{- end }}
  {{- if .env }}
  env:
    {{- range .env }}
    - name: {{ .name | toString | quote }}
      {{- if and (eq .name "MODEL_METADATA") .value }}
      {{- if .value }}
      value: |
        ---
        {{- if .value.name }}
        name: {{ .value.name }}
        {{- end }}
        {{- if .value.versions }}
        versions: {{ .value.versions }}
        {{- end }}
        {{- if .value.platform }}
        platform: {{ .value.platform }}
        {{- end }}
        {{- if .value.inputs }}
        inputs:
          {{- if .value.inputs.messagetype }}
        - messagetype: {{ .value.inputs.messagetype }}
          {{- end }}
          {{- if .value.inputs.schema }}
          schema:
            {{- if .value.inputs.schema.names }}
            names: {{ .value.inputs.schema.names }}
            {{- end }}
            {{- if .value.inputs.schema.shape }}
            shape: {{ .value.inputs.schema.shape }}
            {{- end }}
          {{- end }}
        {{- end }}
        {{- if .value.outputs }}
        outputs:
          {{- if .value.outputs.messagetype }}
        - messagetype: {{ .value.outputs.messagetype }}
          {{- end }}
          {{- if .value.outputs.schema }}
          schema:
            {{- if .value.outputs.schema.names }}
            names: {{ .value.outputs.schema.names }}
            {{- end }}
            {{- if .value.outputs.schema.shape }}
            shape: {{ .value.outputs.schema.shape }}
            {{- end }}
          {{- end }}
        {{- end }}
      {{- end }}
      {{- else if .valueFrom }}
      valueFrom:
        secretKeyRef:
          name: {{ .valueFrom.secretKeyRef.name | toString | quote }}
          key: {{ .valueFrom.secretKeyRef.key }}
      {{- else }}
      value: "{{ .value -}}"
      {{- end }}
    {{- end }}
  {{- end }}
  {{- if .envFrom }}
  envFrom:
    {{- range .envFrom }}
    {{- if .secretRef }}
    - secretRef:
        name: {{ .secretRef.name | toString | quote }}
    {{- end }}
    {{- if .configMapRef }}
    - configMapRef:
        name: {{ .configMapRef.name | toString | quote }}
    {{- end }}
    {{- end }}
  {{- end }}
  {{- if .volumeMounts }}
  volumeMounts:
    {{- range $name, $vm := .volumeMounts }}
    {{- with $vm }}
    - name: {{ .name | toString | quote }}
      mountPath: {{ .mountPath }}
      {{- if .readOnly }}
      readOnly: {{ .readOnly }}
      {{- end }}
    {{- end }}
    {{- end }}
  {{- end }}
  {{- if .resources }}
  resources:
    {{- if .resources.requests }}
    requests:
      {{- if .resources.requests.cpu }}
      cpu: "{{ .resources.requests.cpu }}"
      {{- end }}
      {{- if .resources.requests.memory }}
      memory: "{{ .resources.requests.memory }}"
      {{- end }}
    {{- end }}
    {{- if .resources.limits }}
    limits:
      {{- if .resources.limits.cpu }}
      cpu: "{{ .resources.limits.cpu }}"
      {{- end }}
      {{- if .resources.limits.memory }}
      memory: "{{ .resources.limits.memory }}"
      {{- end }}
    {{- end }}
  {{- end }}
  securityContext:
    runAsUser: 1000
    runAsGroup: 1000
    privileged: false
    allowPrivilegeEscalation: false
    capabilities:
      drop:
        - ALL
  {{- if .liveness }}
  livenessProbe:
    {{- if .liveness.httpGet }}
    httpGet:
      path: {{ .liveness.httpGet.path }}
      port: {{ .liveness.httpGet.port }}
      {{- if .liveness.httpGet.host }}
      host: {{ .liveness.httpGet.host }}
      {{- end }}
      {{- if .liveness.httpGet.scheme }}
      scheme: {{ .liveness.httpGet.scheme }}
      {{- end }}
      {{- if .liveness.httpGet.httpHeaders }}
      httpHeaders:
        {{- range .liveness.httpGet.httpHeaders }}
        - name: {{ .name }}
          value: {{ .value }}
        {{- end }}
      {{- end }}
    {{- end }}
    {{- if .liveness.tcpSocket }}
    tcpSocket:
      port: {{ .liveness.tcpSocket.port }}
      {{- if .liveness.tcpSocket.host }}
      host: {{ .liveness.tcpSocket.host }}
      {{- end }}
    {{- end }}
    {{- if .liveness.exec }}
    exec:
      command:
        {{- range .liveness.exec.command }}
        - {{ . }}
        {{- end }}
    {{- end }}
    {{- if .liveness.grpc }}
    grpc:
      port: {{ .liveness.grpc.port }}
      {{- if .liveness.grpc.service }}
      service: {{ .liveness.grpc.service }}
      {{- end }}
    {{- end }}
    {{- if .liveness.initialDelaySeconds }}
    initialDelaySeconds: {{ .liveness.initialDelaySeconds }}
    {{- end }}
    {{- if .liveness.periodSeconds }}
    periodSeconds: {{ .liveness.periodSeconds }}
    {{- end }}
    {{- if .liveness.timeoutSeconds }}
    timeoutSeconds: {{ .liveness.timeoutSeconds }}
    {{- end }}
    {{- if .liveness.successThreshold }}
    successThreshold: {{ .liveness.successThreshold }}
    {{- end }}
    {{- if .liveness.failureThreshold }}
    failureThreshold: {{ .liveness.failureThreshold }}
    {{- end }}
  {{- end }}
  {{- if .readiness }}
  readinessProbe:
    {{- if .readiness.httpGet }}
    httpGet:
      path: {{ .readiness.httpGet.path }}
      port: {{ .readiness.httpGet.port }}
      {{- if .readiness.httpGet.host }}
      host: {{ .readiness.httpGet.host }}
      {{- end }}
      {{- if .readiness.httpGet.scheme }}
      scheme: {{ .readiness.httpGet.scheme }}
      {{- end }}
      {{- if .readiness.httpGet.httpHeaders }}
      httpHeaders:
        {{- range .readiness.httpGet.httpHeaders }}
        - name: {{ .name }}
          value: {{ .value }}
        {{- end }}
      {{- end }}
    {{- end }}
    {{- if .readiness.tcpSocket }}
    tcpSocket:
      port: {{ .readiness.tcpSocket.port }}
      {{- if .readiness.tcpSocket.host }}
      host: {{ .readiness.tcpSocket.host }}
      {{- end }}
    {{- end }}
    {{- if .readiness.exec }}
    exec:
      command:
        {{- range .readiness.exec.command }}
        - {{ . }}
        {{- end }}
    {{- end }}
    {{- if .readiness.grpc }}
    grpc:
      port: {{ .readiness.grpc.port }}
      {{- if .readiness.grpc.service }}
      service: {{ .readiness.grpc.service }}
      {{- end }}
    {{- end }}
    {{- if .readiness.initialDelaySeconds }}
    initialDelaySeconds: {{ .readiness.initialDelaySeconds }}
    {{- end }}
    {{- if .readiness.periodSeconds }}
    periodSeconds: {{ .readiness.periodSeconds }}
    {{- end }}
    {{- if .readiness.timeoutSeconds }}
    timeoutSeconds: {{ .readiness.timeoutSeconds }}
    {{- end }}
    {{- if .readiness.successThreshold }}
    successThreshold: {{ .readiness.successThreshold }}
    {{- end }}
    {{- if .readiness.failureThreshold }}
    failureThreshold: {{ .readiness.failureThreshold }}
    {{- end }}
  {{- end }}
  {{- if .lifecycle }}
  lifecycle:
    {{- if .lifecycle.postStart }}
    postStart:
      {{- if .lifecycle.postStart.exec }}
      exec:
        command:
          {{- range .lifecycle.postStart.exec.command }}
          - {{ . }}
          {{- end }}
      {{- end }}
      {{- if .lifecycle.postStart.httpGet }}
      httpGet:
        path: {{ .lifecycle.postStart.httpGet.path }}
        port: {{ .lifecycle.postStart.httpGet.port }}
        {{- if .lifecycle.postStart.httpGet.scheme }}
        scheme: {{ .lifecycle.postStart.httpGet.scheme }}
        {{- end }}
        {{- if .lifecycle.postStart.httpGet.host }}
        host: {{ .lifecycle.postStart.httpGet.host }}
        {{- end }}
      {{- end }}
    {{- end }}
    {{- if .lifecycle.preStop }}
    preStop:
      {{- if .lifecycle.preStop.exec }}
      exec:
        command:
          {{- range .lifecycle.preStop.exec.command }}
          - {{ . }}
          {{- end }}
      {{- end }}
      {{- if .lifecycle.preStop.httpGet }}
      httpGet:
        path: {{ .lifecycle.preStop.httpGet.path }}
        port: {{ .lifecycle.preStop.httpGet.port }}
        {{- if .lifecycle.preStop.httpGet.scheme }}
        scheme: {{ .lifecycle.preStop.httpGet.scheme }}
        {{- end }}
        {{- if .lifecycle.preStop.httpGet.host }}
        host: {{ .lifecycle.preStop.httpGet.host }}
        {{- end }}
      {{- end }}
    {{- end }}
  {{- end }}
{{- end -}}
{{- define "seldon.container-s" -}}
  {{ "name: " | indent 2 }}{{ .name | toString | quote }}
  {{- if .image }}
  image: {{ .image }}
  {{- end }}
  {{- if .imagePullPolicy }}
  imagePullPolicy: {{ .imagePullPolicy }}
  {{- end }}
  {{- if .args }}
  args:
    {{- range .args }}
    - {{ . }}
    {{- end }}
  {{- end }}
  {{- if .env }}
  env:
    {{- range .env }}
    - name: {{ .name | toString | quote }}
      {{- if .valueFrom }}
      valueFrom:
        secretKeyRef:
          name: {{ .valueFrom.secretKeyRef.name | toString | quote }}
          key: {{ .valueFrom.secretKeyRef.key }}
      {{- else }}
      value: "{{ .value }}"
      {{- end }}
    {{- end }}
  {{- end }}
  {{- if .envFrom }}
  envFrom:
    {{- range .envFrom }}
    {{- if .secretRef }}
    - secretRef:
        name: {{ .secretRef.name | toString | quote }}
    {{- end }}
    {{- if .configMapRef }}
    - configMapRef:
        name: {{ .configMapRef.name | toString | quote }}
    {{- end }}
    {{- end }}
  {{- end }}
  {{- if .volumeMounts }}
  volumeMounts:
    {{- range $name, $vm := .volumeMounts }}
    {{- with $vm }}
    - name: {{ .name | toString | quote }}
      mountPath: {{ .mountPath }}
      {{- if .readOnly }}
      readOnly: {{ .readOnly }}
      {{- end }}
    {{- end }}
    {{- end }}
  {{- end }}
  {{- if .resources }}
  resources:
    {{- if .resources.requests }}
    requests:
      {{- if .resources.requests.cpu }}
      cpu: "{{ .resources.requests.cpu }}"
      {{- end }}
      {{- if .resources.requests.memory }}
      memory: "{{ .resources.requests.memory }}"
      {{- end }}
    {{- end }}
    {{- if .resources.limits }}
    limits:
      {{- if .resources.limits.cpu }}
      cpu: "{{ .resources.limits.cpu }}"
      {{- end }}
      {{- if .resources.limits.memory }}
      memory: "{{ .resources.limits.memory }}"
      {{- end }}
    {{- end }}
  {{- end }}
  {{- if .liveness }}
  livenessProbe:
    {{- if .liveness.httpGet }}
    httpGet:
      path: {{ .liveness.httpGet.path }}
      port: {{ .liveness.httpGet.port }}
      {{- if .liveness.httpGet.host }}
      host: {{ .liveness.httpGet.host }}
      {{- end }}
      {{- if .liveness.httpGet.scheme }}
      scheme: {{ .liveness.httpGet.scheme }}
      {{- end }}
      {{- if .liveness.httpGet.httpHeaders }}
      httpHeaders:
        {{- range .liveness.httpGet.httpHeaders }}
        - name: {{ .name }}
          value: {{ .value }}
        {{- end }}
      {{- end }}
    {{- end }}
    {{- if .liveness.tcpSocket }}
    tcpSocket:
      port: {{ .liveness.tcpSocket.port }}
      {{- if .liveness.tcpSocket.host }}
      host: {{ .liveness.tcpSocket.host }}
      {{- end }}
    {{- end }}
    {{- if .liveness.exec }}
    exec:
      command:
        {{- range .liveness.exec.command }}
        - {{ . }}
        {{- end }}
    {{- end }}
    {{- if .liveness.grpc }}
    grpc:
      port: {{ .liveness.grpc.port }}
      {{- if .liveness.grpc.service }}
      service: {{ .liveness.grpc.service }}
      {{- end }}
    {{- end }}
    {{- if .liveness.initialDelaySeconds }}
    initialDelaySeconds: {{ .liveness.initialDelaySeconds }}
    {{- end }}
    {{- if .liveness.periodSeconds }}
    periodSeconds: {{ .liveness.periodSeconds }}
    {{- end }}
    {{- if .liveness.timeoutSeconds }}
    timeoutSeconds: {{ .liveness.timeoutSeconds }}
    {{- end }}
    {{- if .liveness.successThreshold }}
    successThreshold: {{ .liveness.successThreshold }}
    {{- end }}
    {{- if .liveness.failureThreshold }}
    failureThreshold: {{ .liveness.failureThreshold }}
    {{- end }}
  {{- end }}
  {{- if .readiness }}
  readinessProbe:
    {{- if .readiness.httpGet }}
    httpGet:
      path: {{ .readiness.httpGet.path }}
      port: {{ .readiness.httpGet.port }}
      {{- if .readiness.httpGet.host }}
      host: {{ .readiness.httpGet.host }}
      {{- end }}
      {{- if .readiness.httpGet.scheme }}
      scheme: {{ .readiness.httpGet.scheme }}
      {{- end }}
      {{- if .readiness.httpGet.httpHeaders }}
      httpHeaders:
        {{- range .readiness.httpGet.httpHeaders }}
        - name: {{ .name }}
          value: {{ .value }}
        {{- end }}
      {{- end }}
    {{- end }}
    {{- if .readiness.tcpSocket }}
    tcpSocket:
      port: {{ .readiness.tcpSocket.port }}
      {{- if .readiness.tcpSocket.host }}
      host: {{ .readiness.tcpSocket.host }}
      {{- end }}
    {{- end }}
    {{- if .readiness.exec }}
    exec:
      command:
        {{- range .readiness.exec.command }}
        - {{ . }}
        {{- end }}
    {{- end }}
    {{- if .readiness.grpc }}
    grpc:
      port: {{ .readiness.grpc.port }}
      {{- if .readiness.grpc.service }}
      service: {{ .readiness.grpc.service }}
      {{- end }}
    {{- end }}
    {{- if .readiness.initialDelaySeconds }}
    initialDelaySeconds: {{ .readiness.initialDelaySeconds }}
    {{- end }}
    {{- if .readiness.periodSeconds }}
    periodSeconds: {{ .readiness.periodSeconds }}
    {{- end }}
    {{- if .readiness.timeoutSeconds }}
    timeoutSeconds: {{ .readiness.timeoutSeconds }}
    {{- end }}
    {{- if .readiness.successThreshold }}
    successThreshold: {{ .readiness.successThreshold }}
    {{- end }}
    {{- if .readiness.failureThreshold }}
    failureThreshold: {{ .readiness.failureThreshold }}
    {{- end }}
  {{- end }}
  {{- if .lifecycle }}
  lifecycle:
    {{- if .lifecycle.postStart }}
    postStart:
      {{- if .lifecycle.postStart.exec }}
      exec:
        command:
          {{- range .lifecycle.postStart.exec.command }}
          - {{ . }}
          {{- end }}
      {{- end }}
      {{- if .lifecycle.postStart.httpGet }}
      httpGet:
        path: {{ .lifecycle.postStart.httpGet.path }}
        port: {{ .lifecycle.postStart.httpGet.port }}
        {{- if .lifecycle.postStart.httpGet.scheme }}
        scheme: {{ .lifecycle.postStart.httpGet.scheme }}
        {{- end }}
        {{- if .lifecycle.postStart.httpGet.host }}
        host: {{ .lifecycle.postStart.httpGet.host }}
        {{- end }}
      {{- end }}
    {{- end }}
    {{- if .lifecycle.preStop }}
    preStop:
      {{- if .lifecycle.preStop.exec }}
      exec:
        command:
          {{- range .lifecycle.preStop.exec.command }}
          - {{ . }}
          {{- end }}
      {{- end }}
      {{- if .lifecycle.preStop.httpGet }}
      httpGet:
        path: {{ .lifecycle.preStop.httpGet.path }}
        port: {{ .lifecycle.preStop.httpGet.port }}
        {{- if .lifecycle.preStop.httpGet.scheme }}
        scheme: {{ .lifecycle.preStop.httpGet.scheme }}
        {{- end }}
        {{- if .lifecycle.preStop.httpGet.host }}
        host: {{ .lifecycle.preStop.httpGet.host }}
        {{- end }}
      {{- end }}
    {{- end }}
  {{- end }}
{{- end -}}
{{- define "common.helm-labels" -}}
app.kubernetes.io/managed-by: {{ .Release.Service | quote }}
app.kubernetes.io/instance: {{ .Release.Name | quote }}
app.kubernetes.io/revision: {{ .Release.Revision | quote }}
app.dognauts/subjectArea: {{ .Values.subjectArea }}
{{- end -}}
