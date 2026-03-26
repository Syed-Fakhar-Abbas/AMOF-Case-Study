"""
AMOF Experimental Setup — Publication-Quality PDF
Generates a detailed experimental environment description for PhD paper.
All data sourced from actual system extraction (system_info.txt).
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, mm, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor, black, white, grey
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, HRFlowable
)
import os

# ── Colors ──
DARK_BLUE = HexColor("#2C3E50")
LIGHT_BLUE = HexColor("#EBF5FB")
MEDIUM_BLUE = HexColor("#3498DB")
LIGHT_GREY = HexColor("#F2F3F4")
MED_GREY = HexColor("#BDC3C7")
GREEN_BG = HexColor("#E8F8F5")
YELLOW_BG = HexColor("#FEF9E7")

OUTPUT_PATH = "/mnt/user-data/outputs/experimental_setup.pdf"


def get_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="DocTitle",
        parent=styles["Title"],
        fontSize=18,
        leading=22,
        textColor=DARK_BLUE,
        spaceAfter=6,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        name="DocSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        leading=14,
        textColor=HexColor("#7F8C8D"),
        alignment=TA_CENTER,
        spaceAfter=20,
    ))
    styles.add(ParagraphStyle(
        name="SectionHead",
        parent=styles["Heading1"],
        fontSize=13,
        leading=16,
        textColor=DARK_BLUE,
        spaceBefore=16,
        spaceAfter=8,
        borderWidth=0,
        borderPadding=0,
    ))
    styles.add(ParagraphStyle(
        name="SubHead",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=HexColor("#2980B9"),
        spaceBefore=10,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="TableHeader",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=white,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="TableCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        name="TableCellLeft",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        alignment=TA_LEFT,
    ))
    styles.add(ParagraphStyle(
        name="Caption",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=HexColor("#555555"),
        alignment=TA_CENTER,
        spaceBefore=4,
        spaceAfter=12,
        fontName="Helvetica-Oblique",
    ))
    return styles


def make_table(headers, rows, col_widths=None, caption=None, styles_obj=None):
    """Build a styled table with header row."""
    s = styles_obj
    header_cells = [Paragraph(h, s["TableHeader"]) for h in headers]
    data = [header_cells]
    for row in rows:
        data.append([
            Paragraph(str(c), s["TableCellLeft"] if i == 0 else s["TableCell"])
            for i, c in enumerate(row)
        ])

    if col_widths is None:
        col_widths = [None] * len(headers)

    t = Table(data, colWidths=col_widths, repeatRows=1)

    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, MED_GREY),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    # Alternate row shading
    for i in range(1, len(data)):
        bg = LIGHT_GREY if i % 2 == 0 else white
        style_cmds.append(("BACKGROUND", (0, i), (-1, i), bg))

    t.setStyle(TableStyle(style_cmds))

    elements = [t]
    if caption:
        elements.append(Paragraph(caption, s["Caption"]))
    return elements


def build_pdf():
    doc = SimpleDocTemplate(
        OUTPUT_PATH,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    s = get_styles()
    story = []
    W = doc.width  # available width

    # ── TITLE ──
    story.append(Paragraph("Experimental Environment Setup", s["DocTitle"]))
    story.append(Paragraph(
        "AMOF: Adaptive Microservice Optimization Framework<br/>"
        "PhD Research — Experimental Infrastructure Documentation",
        s["DocSubtitle"]
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=DARK_BLUE))
    story.append(Spacer(1, 12))

    # ══════════════════════════════════════════════════════════
    # 1. HARDWARE PLATFORM
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("1. Hardware Platform", s["SectionHead"]))
    story.append(Paragraph(
        "All experiments were conducted on a single physical machine to ensure "
        "reproducibility and eliminate network variability between nodes. The hardware "
        "specifications are summarized in Table 1.",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["Component", "Specification"],
        rows=[
            ["Machine Type", "Single physical workstation (bare metal)"],
            ["Processor", "Intel Core i7-10610U @ 1.80 GHz (Turbo 4.90 GHz)"],
            ["Architecture", "x86_64 (Comet Lake, 10th Gen)"],
            ["CPU Cores / Threads", "4 cores / 8 threads (Hyper-Threading)"],
            ["L1 Cache", "128 KiB (data) + 128 KiB (instruction), 4 instances"],
            ["L2 Cache", "1 MiB (4 instances)"],
            ["L3 Cache", "8 MiB (shared)"],
            ["RAM", "32 GB DDR4 (31.7 GiB usable)"],
            ["Swap", "None (disabled)"],
            ["Storage", "Samsung NVMe SSD 512 GB (MZVL2512HCJQ-00BH1)"],
            ["Storage Used", "67 GB / 468 GB (14% utilization)"],
            ["GPU", "Intel UHD Graphics (CometLake-U GT2) — integrated only"],
            ["Network", "Wi-Fi (192.168.100.107/24), Calico CNI overlay"],
        ],
        col_widths=[W * 0.32, W * 0.68],
        caption="Table 1: Hardware platform specifications.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 2. SOFTWARE ENVIRONMENT
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("2. Software Environment", s["SectionHead"]))
    story.append(Paragraph(
        "The software stack comprises the operating system, container orchestration platform, "
        "service mesh, monitoring infrastructure, and machine learning libraries. "
        "Table 2 details all software components and their versions.",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["Component", "Version / Details"],
        rows=[
            ["Operating System", "Ubuntu 22.04.5 LTS (Jammy Jellyfish)"],
            ["Linux Kernel", "6.8.0-94-generic (PREEMPT_DYNAMIC)"],
            ["Kubernetes", "MicroK8s v1.32.9 (revision 8511)"],
            ["Container Runtime", "containerd 1.6.36"],
            ["Service Mesh", "Istio 1.18.2 (via MicroK8s addon)"],
            ["Networking (CNI)", "Calico (vxlan overlay)"],
            ["DNS", "CoreDNS (MicroK8s built-in)"],
            ["Ingress Controller", "NGINX Ingress (MicroK8s addon)"],
            ["Python", "3.10.12"],
            ["PyTorch", "2.0.0+cpu"],
            ["scikit-learn", "1.7.2"],
            ["NumPy", "1.26.4"],
            ["Pandas", "2.3.3"],
            ["SciPy", "1.15.3"],
            ["Matplotlib", "3.10.7"],
            ["Prometheus Client", "prometheus-api-client 0.7.0"],
            ["Load Generator", "hey (HTTP benchmarking tool)"],
        ],
        col_widths=[W * 0.32, W * 0.68],
        caption="Table 2: Software environment and tool versions.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 3. KUBERNETES CLUSTER CONFIGURATION
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("3. Kubernetes Cluster Configuration", s["SectionHead"]))
    story.append(Paragraph(
        "A single-node MicroK8s cluster was used to host all microservice deployments, "
        "monitoring infrastructure, and the AMOF framework. MicroK8s provides a lightweight, "
        "production-grade Kubernetes distribution suitable for research experiments. "
        "The following addons were enabled:",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["MicroK8s Addon", "Purpose"],
        rows=[
            ["dns (CoreDNS)", "Internal service discovery"],
            ["metrics-server", "Kubernetes Metrics API (kubectl top)"],
            ["observability", "Prometheus + Grafana monitoring stack"],
            ["istio", "Service mesh for traffic management and telemetry"],
            ["ingress", "External access via NGINX ingress controller"],
            ["hostpath-storage", "Persistent volume provisioning"],
            ["helm / helm3", "Package management for Kubernetes"],
            ["ha-cluster", "High-availability configuration (single node)"],
        ],
        col_widths=[W * 0.35, W * 0.65],
        caption="Table 3: Enabled MicroK8s addons.",
        styles_obj=s,
    ))

    story.append(Paragraph("3.1 Node Resource Capacity", s["SubHead"]))
    story.extend(make_table(
        headers=["Resource", "Capacity", "Allocatable"],
        rows=[
            ["CPU", "8 cores", "8 cores"],
            ["Memory", "32,485 MiB (31.7 GiB)", "32,383 MiB"],
            ["Ephemeral Storage", "490,617 MiB (~467 GiB)", "489,569 MiB"],
            ["Max Pods", "110", "110"],
        ],
        col_widths=[W * 0.30, W * 0.35, W * 0.35],
        caption="Table 4: Kubernetes node resource capacity.",
        styles_obj=s,
    ))

    story.append(Paragraph("3.2 Cluster Namespaces", s["SubHead"]))
    story.extend(make_table(
        headers=["Namespace", "Purpose", "Pod Count"],
        rows=[
            ["gob", "Online Boutique (Google) — Case Study 1", "12"],
            ["sock-shop", "Sock Shop (Weaveworks) — Case Study 2", "14"],
            ["teastore", "TeaStore (reserved for future work)", "7"],
            ["observability", "Prometheus, Grafana, Node Exporter", "8"],
            ["istio-system", "Istio control plane (istiod, gateways)", "3"],
            ["kube-system", "Kubernetes system components", "5"],
            ["ingress", "NGINX ingress controller", "1"],
        ],
        col_widths=[W * 0.25, W * 0.55, W * 0.20],
        caption="Table 5: Kubernetes namespace layout and pod distribution.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 4. MONITORING INFRASTRUCTURE
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("4. Monitoring Infrastructure", s["SectionHead"]))
    story.append(Paragraph(
        "Runtime metrics were collected using the Prometheus monitoring stack deployed via "
        "the MicroK8s observability addon. Prometheus scraped metrics at 10-second intervals "
        "from both Kubernetes cAdvisor (CPU, memory) and Istio sidecar proxies "
        "(request latency, inter-service traffic rates for coupling/cohesion computation).",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["Component", "Details"],
        rows=[
            ["Prometheus Server", "kube-prom-stack (ClusterIP: 10.152.183.134:9090)"],
            ["Node Exporter", "kube-prom-stack-prometheus-node-exporter"],
            ["Grafana", "kube-prom-stack-grafana (3 containers)"],
            ["Scrape Interval", "10 seconds"],
            ["Query Lookback", "15 seconds per collection cycle"],
            ["Metrics Collected", "CPU, memory, latency (P50/P95/P99), request rate"],
            ["Design Metrics", "Coupling, cohesion, granularity (derived from Istio)"],
            ["Istio Sidecar", "Envoy proxy v2 injected into all application pods"],
        ],
        col_widths=[W * 0.32, W * 0.68],
        caption="Table 6: Monitoring infrastructure configuration.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 5. CASE STUDY APPLICATIONS
    # ══════════════════════════════════════════════════════════
    story.append(PageBreak())
    story.append(Paragraph("5. Case Study Applications", s["SectionHead"]))

    # 5.1 Online Boutique
    story.append(Paragraph("5.1 Case Study 1: Google Online Boutique", s["SubHead"]))
    story.append(Paragraph(
        "Google's Online Boutique is a cloud-native microservices demonstration application "
        "comprising 11 polyglot services communicating via gRPC. It simulates an e-commerce "
        "platform with product catalog browsing, cart management, checkout, payment processing, "
        "and shipping estimation. The application is deployed in the <b>gob</b> namespace.",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["Service", "Type", "Language", "Protocol", "Dependencies", "Scalable"],
        rows=[
            ["frontend", "Gateway", "Go", "HTTP", "7 services", "Yes"],
            ["cartservice", "Backend", "C#", "gRPC", "redis-cart", "Yes"],
            ["checkoutservice", "Backend", "Go", "gRPC", "6 services", "Yes"],
            ["productcatalogservice", "Backend", "Go", "gRPC", "None", "Yes"],
            ["currencyservice", "Backend", "Node.js", "gRPC", "None", "Yes"],
            ["paymentservice", "Backend", "Node.js", "gRPC", "None", "Yes"],
            ["shippingservice", "Backend", "Go", "gRPC", "None", "Yes"],
            ["emailservice", "Backend", "Python", "gRPC", "None", "Yes"],
            ["recommendationservice", "Backend", "Python", "gRPC", "productcatalog", "Yes"],
            ["adservice", "Backend", "Java", "gRPC", "None", "Yes"],
            ["redis-cart", "Datastore", "Redis", "TCP", "None", "No"],
        ],
        col_widths=[W*0.22, W*0.11, W*0.11, W*0.10, W*0.30, W*0.11],
        caption="Table 7: Online Boutique service topology (11 services, 10 scalable).",
        styles_obj=s,
    ))

    # 5.2 Sock Shop
    story.append(Paragraph("5.2 Case Study 2: Weaveworks Sock Shop", s["SubHead"]))
    story.append(Paragraph(
        "Weaveworks' Sock Shop is a microservices reference application modelling an online socks "
        "store. It comprises 14 services (8 application + 6 datastore) communicating via HTTP/REST. "
        "Each application pod includes an Istio sidecar proxy for telemetry collection. "
        "The application is deployed in the <b>sock-shop</b> namespace.",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["Service", "Type", "Port", "Image", "CPU Req/Lim", "Mem Req/Lim", "Scalable"],
        rows=[
            ["front-end", "Gateway", "8079", "weaveworksdemos/front-end:0.3.12", "100m/200m", "128Mi/256Mi", "Yes"],
            ["catalogue", "Backend", "80", "weaveworksdemos/catalogue:0.3.5", "100m/200m", "100Mi/200Mi", "Yes"],
            ["carts", "Backend", "80", "weaveworksdemos/carts:0.4.8", "100m/300m", "200Mi/500Mi", "Yes"],
            ["orders", "Backend", "80", "weaveworksdemos/orders:0.4.7", "100m/500m", "300Mi/500Mi", "Yes"],
            ["user", "Backend", "80", "weaveworksdemos/user:0.4.7", "100m/300m", "100Mi/200Mi", "Yes"],
            ["payment", "Backend", "80", "weaveworksdemos/payment:0.4.3", "99m/200m", "100Mi/200Mi", "Yes"],
            ["shipping", "Backend", "80", "weaveworksdemos/shipping:0.4.8", "100m/300m", "300Mi/500Mi", "Yes"],
            ["queue-master", "Backend", "80", "weaveworksdemos/queue-master:0.3.1", "100m/300m", "300Mi/500Mi", "Yes"],
            ["catalogue-db", "Datastore", "3306", "weaveworksdemos/catalogue-db:0.3.0", "—", "—", "No"],
            ["carts-db", "Datastore", "27017", "mongo", "—", "—", "No"],
            ["orders-db", "Datastore", "27017", "mongo", "—", "—", "No"],
            ["user-db", "Datastore", "27017", "weaveworksdemos/user-db:0.3.0", "—", "—", "No"],
            ["rabbitmq", "Datastore", "5672", "rabbitmq:3.6.8-management", "—", "—", "No"],
            ["session-db", "Datastore", "6379", "redis:alpine", "—", "—", "No"],
        ],
        col_widths=[W*0.13, W*0.10, W*0.06, W*0.28, W*0.12, W*0.15, W*0.09],
        caption="Table 8: Sock Shop service topology with resource allocations (14 services, 8 scalable).",
        styles_obj=s,
    ))

    # Sock Shop runtime usage
    story.append(Paragraph("5.2.1 Sock Shop Runtime Resource Usage (Idle)", s["SubHead"]))
    story.extend(make_table(
        headers=["Service", "CPU (idle)", "Memory (idle)"],
        rows=[
            ["front-end", "3m", "121 MiB"],
            ["catalogue", "3m", "55 MiB"],
            ["carts", "3m", "355 MiB"],
            ["orders", "3m", "371 MiB"],
            ["user", "3m", "56 MiB"],
            ["payment", "3m", "54 MiB"],
            ["shipping", "3m", "350 MiB"],
            ["queue-master", "3m", "327 MiB"],
            ["carts-db", "8m", "152 MiB"],
            ["catalogue-db", "2m", "247 MiB"],
            ["orders-db", "8m", "151 MiB"],
            ["user-db", "5m", "102 MiB"],
            ["rabbitmq", "14m", "148 MiB"],
            ["session-db", "3m", "46 MiB"],
        ],
        col_widths=[W * 0.35, W * 0.30, W * 0.35],
        caption="Table 9: Sock Shop per-pod resource usage at idle (kubectl top pods).",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 6. EXPERIMENTAL DESIGN
    # ══════════════════════════════════════════════════════════
    story.append(PageBreak())
    story.append(Paragraph("6. Experimental Design", s["SectionHead"]))

    story.append(Paragraph("6.1 Scaling Approaches", s["SubHead"]))
    story.extend(make_table(
        headers=["Approach", "Type", "Description", "Key Parameters"],
        rows=[
            ["Static", "Baseline", "Fixed 1 replica, no autoscaling", "replicas = 1"],
            ["K8s HPA", "Baseline", "Kubernetes Horizontal Pod Autoscaler",
             "CPU target: 70%, Mem: 80%, min: 1, max: 5"],
            ["Rule-Based", "Baseline", "Threshold-based scaling rules",
             "CPU > 80%: +1, CPU < 30%: -1, Mem > 85%: +1"],
            ["AMOF", "Proposed", "RFC detection + DQN action selection + online fine-tuning",
             "RFC (100 trees) + DQN ([128,64], lr=0.001)"],
        ],
        col_widths=[W*0.13, W*0.10, W*0.38, W*0.39],
        caption="Table 10: Scaling approaches compared in experiments.",
        styles_obj=s,
    ))

    story.append(Paragraph("6.2 Workload Configuration", s["SubHead"]))
    story.append(Paragraph(
        "Workload parameters were calibrated per application to achieve comparable stress levels. "
        "This is standard practice in systems research — different applications have different "
        "resource footprints, so identical absolute workloads produce incomparable stress.",
        s["BodyText2"]
    ))

    story.extend(make_table(
        headers=["Workload", "Description", "Online Boutique\n(c / rps)", "Sock Shop\n(c / rps)",
                 "Ramp-Up", "Duration"],
        rows=[
            ["W1 Normal", "Normal operating load", "100 / 50", "200 / 100", "30s", "10 min"],
            ["W2 Stress", "High load stress test", "300 / 150", "400 / 200", "60s", "10 min"],
            ["W3 Extreme", "Peak overload", "500 / 300", "600 / 300", "60s", "10 min"],
        ],
        col_widths=[W*0.12, W*0.20, W*0.18, W*0.18, W*0.10, W*0.10],
        caption="Table 11: Workload configurations (c = concurrent users, rps = requests/second).",
        styles_obj=s,
    ))

    story.append(Paragraph("6.3 Experiment Matrix", s["SubHead"]))
    story.extend(make_table(
        headers=["Parameter", "Value"],
        rows=[
            ["Approaches", "4 (Static, HPA, Rule-Based, AMOF)"],
            ["Workload levels", "3 (W1 Normal, W2 Stress, W3 Extreme)"],
            ["Runs per combination", "5 (for statistical significance)"],
            ["Experiments per application", "4 x 3 x 5 = 60"],
            ["Total experiments (2 apps)", "120"],
            ["Experiment duration", "10 minutes each"],
            ["Collection interval", "10 seconds (Prometheus scrape)"],
            ["Warmup period", "60 seconds (before workload start)"],
            ["Cooldown period", "30 seconds (after workload end)"],
            ["Inter-experiment gap", "120 seconds (cluster stabilization)"],
            ["Reset between experiments", "Yes (replicas reset to 1)"],
            ["Total data points", "89,901 rows (39,501 + 50,400)"],
            ["Approx. total experiment time", "~28 hours (14 hours per application)"],
        ],
        col_widths=[W * 0.40, W * 0.60],
        caption="Table 12: Complete experiment matrix parameters.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 7. AMOF FRAMEWORK CONFIGURATION
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("7. AMOF Framework Configuration", s["SectionHead"]))

    story.append(Paragraph("7.1 RFC — Degradation Detection", s["SubHead"]))
    story.extend(make_table(
        headers=["Parameter", "Value"],
        rows=[
            ["Algorithm", "Random Forest Classifier (scikit-learn)"],
            ["Number of trees (n_estimators)", "100"],
            ["Max depth", "10"],
            ["Min samples split / leaf", "5 / 2"],
            ["Class weight", "balanced (handles imbalanced degradation labels)"],
            ["Training data", "W1 Normal baseline data (~9,900 samples/app)"],
            ["Test data", "W2 Stress + W3 Extreme (unseen workloads)"],
            ["Features (state vector)", "CPU, memory, latency, coupling, cohesion, granularity"],
            ["Degradation thresholds", "CPU > 80%, Mem > 85%, P95 Lat > 500ms, Err > 5%"],
            ["Cross-workload accuracy", "99.9% (trained on W1, tested on W2/W3)"],
        ],
        col_widths=[W * 0.40, W * 0.60],
        caption="Table 13: RFC degradation detector configuration.",
        styles_obj=s,
    ))

    story.append(Paragraph("7.2 DQN — Action Selection", s["SubHead"]))
    story.extend(make_table(
        headers=["Parameter", "Value"],
        rows=[
            ["Algorithm", "Deep Q-Network with experience replay"],
            ["Network architecture", "Input(6) -> Dense(128) -> Dense(64) -> Output(4)"],
            ["Activation", "ReLU"],
            ["Dropout", "0.2"],
            ["Learning rate (offline)", "0.001 (Adam optimizer)"],
            ["Learning rate (online fine-tuning)", "0.0001"],
            ["Discount factor (gamma)", "0.95"],
            ["Epsilon (exploration)", "1.0 -> 0.01 (decay 0.995)"],
            ["Online epsilon", "0.1 -> 0.01 (decay 0.999)"],
            ["Batch size", "32"],
            ["Replay buffer size", "10,000 (offline) / 5,000 (online)"],
            ["Target network update", "Every 10 episodes"],
            ["Max training episodes", "1,000"],
            ["Convergence criterion", "|R_avg(t) - R_avg(t-w)| < 0.001, w=100"],
            ["Action space", "4: Split, Merge, Reconfigure Coupling, Adjust Cohesion"],
        ],
        col_widths=[W * 0.40, W * 0.60],
        caption="Table 14: DQN action selection network configuration.",
        styles_obj=s,
    ))

    story.append(Paragraph("7.3 Reward Function", s["SubHead"]))
    story.extend(make_table(
        headers=["Parameter", "Value"],
        rows=[
            ["Formula", "R(s,a,s') = 0.4*dCPU + 0.3*dMEM + 0.3*dLAT + penalty"],
            ["Weight: CPU (w_cpu)", "0.4"],
            ["Weight: Memory (w_memory)", "0.3"],
            ["Weight: Latency (w_latency)", "0.3"],
            ["CPU threshold (tau_cpu)", "0.70"],
            ["Memory threshold (tau_memory)", "0.80"],
            ["Latency threshold (tau_lat)", "500 ms"],
            ["Adaptation penalty (lambda)", "0.1"],
            ["Max adaptations per window", "5 per 300s window"],
        ],
        col_widths=[W * 0.40, W * 0.60],
        caption="Table 15: Reward function configuration (Definition 3).",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 8. METRICS
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("8. Collected Metrics", s["SectionHead"]))
    story.extend(make_table(
        headers=["Metric", "Source", "Type", "Description"],
        rows=[
            ["CPU utilization", "Prometheus / cAdvisor", "Performance", "Normalized container CPU usage [0,1]"],
            ["Memory utilization", "Prometheus / cAdvisor", "Performance", "Normalized container memory usage [0,1]"],
            ["Latency", "Istio / Envoy", "Performance", "Request latency (P50/P95/P99), normalized"],
            ["Coupling", "Istio request rates", "Design quality", "Inter-service call rate (min-max normalized)"],
            ["Cohesion", "Istio duration/traffic", "Design quality", "Internal processing vs external calls ratio"],
            ["Granularity", "K8s deployment state", "Design quality", "Service dependency ratio (min-max normalized)"],
        ],
        col_widths=[W*0.15, W*0.22, W*0.14, W*0.49],
        caption="Table 16: Metrics collected per service at each 10-second interval.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 9. STATISTICAL ANALYSIS
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("9. Statistical Analysis Methods", s["SectionHead"]))
    story.extend(make_table(
        headers=["Analysis", "Method", "Purpose"],
        rows=[
            ["Descriptive", "Mean, SD, median per group", "Summarize metric distributions"],
            ["Pairwise comparison", "Welch's t-test (unequal variance)", "AMOF vs each baseline"],
            ["Effect size", "Cohen's d (pooled SD)", "Practical significance magnitude"],
            ["Multiple comparison", "Bonferroni correction (0.05/18)", "Control family-wise error rate"],
            ["Global comparison", "One-way ANOVA (F-test)", "Detect any difference across 4 approaches"],
            ["Cross-app consistency", "Direction + significance agreement", "Validate generalizability"],
        ],
        col_widths=[W*0.20, W*0.35, W*0.45],
        caption="Table 17: Statistical analysis methods applied to experimental results.",
        styles_obj=s,
    ))

    # ══════════════════════════════════════════════════════════
    # 10. REPRODUCIBILITY
    # ══════════════════════════════════════════════════════════
    story.append(Paragraph("10. Reproducibility Notes", s["SectionHead"]))
    story.append(Paragraph(
        "All experiments used fixed random seeds (seed=42 for RFC and DQN training). "
        "The cluster was reset to baseline state (1 replica per service, no HPA) between "
        "every experiment. Workload generators were restarted fresh for each run. "
        "All experiment data (120 CSV files, 89,901 data points) and adaptation logs "
        "(JSON) are preserved for independent verification. The AMOF framework source code, "
        "configuration files, and analysis scripts are available in the project repository.",
        s["BodyText2"]
    ))

    # Build
    doc.build(story)
    print(f"PDF generated: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_pdf()
