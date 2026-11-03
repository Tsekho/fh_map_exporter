using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.Engine;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using Newtonsoft.Json.Linq;
using Serilog;
using CUE4Parse.UE4.Assets;

namespace Exporter
{
    // Rail tracks (BP*RailTrackSpline*) carry no mesh in the level: the game's
    // USplineConnectorComponent builds them at runtime between the actor's own frame
    // and its FrontSocket. Rebuild them the same way: Spline-mode MeshConfigs become
    // ordinary "splines" entries, Interval-mode ones (ties, trackbed sides) are added
    // to the actor's "blueprints" entry.
    //
    // Reverse-engineered from the U67 client (archived exe):
    //   path      0x140dc1a50 -> biarc 0x141143900 / arc 0x141143510 (Ryan Juckett's 3D
    //             biarc in the connector's space: start at the origin along +X, end at the
    //             FrontSocket along its +X; built only when the socket is in front)
    //   evaluate  0x14113c700; frame 0x140dccce0 / 0x140de2e90 (bWorldSpaceArcTangents:
    //             yaw/pitch of the world tangent, no roll)
    //   surface   0x140dc3330 / 0x140dc2b60: a sample every SurfaceSampleResolution, two
    //             traces (z +-10 m) at +-radius across the track, delta = hit z - track z;
    //             the landscape components' heights stand in for the traces here
    //   ranges    0x140de7280: Spline configs one range per arc, others one over the
    //             track; bReactToSurface keeps where the deltas are within bounds (ends
    //             interpolated), overlaps go to the lowest config index,
    //             CopyPlacementRangeFrom shares ranges, end caps go on free track ends
    //   meshes    Spline: one spline mesh per range, tangent 4 r tan(theta / 4) (Hermite
    //             midpoint on the arc); Interval: min(100, round(len / I)) instances
    //   defaults  ctor 0x140db7b60
    // Not reproduced: traces hitting structures or water, random variance, decals,
    // IntervalDeltaPerDegree, MaxArcAngle, sockets joined to anything but rail tracks.
    internal sealed partial class MapExporter
    {
        private sealed class RailMeshConfig
        {
            public List<(string name, FPackageIndex idx)> Meshes = [];
            public int Mode, Axis, CopyFrom = -1, MaxInstances;
            public bool CollisionOnly, NoCollision, Extend, Evenly, Center, Fill, Scale;
            public bool DisplayOnInvalid, EndCap, EndCapSockets, React, BothSides;
            public double MinSplineLength, Interval, StartOffset, EndOffset;
            public double[] StartOffset2 = [0, 0], EndOffset2 = [0, 0];
            public double[] RelLoc = [0, 0, 0], RelScale = [1, 1, 1];
            public double[,] RelRot = TransformMath.Identity3x3;
            public double Lower = double.MinValue, Upper = double.MaxValue;
            public double CapLength;
        }

        private sealed class RailClass
        {
            public int PathMode;
            public bool WorldTangents;
            public double MinRadius, MaxRadius, SampleRes, SampleRadius;
            public List<RailMeshConfig> Configs = [];
        }

        private readonly Dictionary<string, RailClass?> _railClassCache = [];
        private LandscapeStitcher.HeightGrid? _ground;
        private readonly List<double[]> _railEnds = [];

        private const double TraceHalf    = 1000.0;  // cm: traces from z + 10 m to z - 10 m
        private const double ConnectDist  = 50.0;    // cm: track ends this close are joined
        private const int    MaxPerRange  = 100;     // Interval instances per range

        // -- per map --------------------------------------------------------------------

        // Track ends (for end caps) and, if the map has rails, the landscape heights.
        private void PrepareRails(List<MapItem> items, Package pkg, string mapName)
        {
            _ground = null;
            _railEnds.Clear();
            foreach (var item in items)
                if (RailFrames(item) is var (c, t) && c != null)
                {
                    _railEnds.Add(c.GlobLoc!);
                    _railEnds.Add(t!.GlobLoc!);
                }
            if (_railEnds.Count == 0) return;
            Log.Information("Sampling landscape for {0} rail track(s)…", _railEnds.Count / 2);
            _ground = LandscapeStitcher.BuildHeightGrid(pkg, mapName);
            if (_ground == null)
                Log.Warning("No landscape in {0}: rail trackbeds fall back to the no-ground case", mapName);
        }

        private (MapItem? conn, MapItem? target) RailFrames(MapItem item)
        {
            if (item.Export == null || item.CreatedBy != null || !item.IsBlueprint) return (null, null);
            var conn = item.Created.FirstOrDefault(c => c.ExportType == "SplineConnectorComponent");
            var target = item.Created.FirstOrDefault(c => c.Export.Name == "FrontSocket");
            if (conn?.GlobLoc == null || target?.GlobLoc == null) return (null, null);
            return (conn, target);
        }

        // Adds the rebuilt track of a rail actor: spline pieces to `splines`, interval
        // pieces to the actor's blueprint entry. Returns whether anything was added there.
        private bool SerializeRail(MapItem item, JObject meshDict, Dictionary<string, List<double[]>> splines)
        {
            var (conn, target) = RailFrames(item);
            if (conn == null || item.BlueprintPath == null) return false;
            if (!_railClassCache.TryGetValue(item.BlueprintPath, out var cls))
            {
                cls = BuildRailClass(item.BlueprintPath);
                _railClassCache[item.BlueprintPath] = cls;
            }
            if (cls == null || cls.PathMode != 2) return false;

            var track = new RailTrack(conn.GlobLoc!, conn.GlobRot!, target!.GlobLoc!, target.GlobRot!, cls);
            if (track.Arcs == null || track.Length <= 1.0) return false;

            bool Linked(double[] p) => _railEnds.Any(q =>
                !ReferenceEquals(q, conn.GlobLoc) && !ReferenceEquals(q, target.GlobLoc) && Dist(p, q) < ConnectDist);

            bool added = false;
            foreach (var (cfg, entry, spline) in track.Build(_ground, Linked(conn.GlobLoc!), Linked(target.GlobLoc!)))
            {
                var (mn, idx) = cfg.Meshes[0];
                ExportMesh(idx);
                if (spline)
                {
                    if (!splines.ContainsKey(mn)) splines[mn] = [];
                    splines[mn].Add(entry);
                }
                else
                {
                    if (!meshDict.ContainsKey(mn)) meshDict[mn] = new JArray();
                    ((JArray)meshDict[mn]!).Add(ToJArray(entry));
                    added = true;
                }
            }
            return added;
        }

        private static double Dist(double[] a, double[] b) =>
            Math.Sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));

        // -- blueprint settings ---------------------------------------------------------

        // Connector templates along the class chain, most derived first: a property comes
        // from the first template that declares it, else the native default.
        private RailClass? BuildRailClass(string bpPath)
        {
            if (!_provider.TryLoadPackage(bpPath, out var pkg)) return null;
            UBlueprintGeneratedClass? bgc = null;
            foreach (var e in pkg.GetExports())
                if (e is UBlueprintGeneratedClass c) { bgc = c; break; }

            var chain = new List<UObject>();
            while (bgc != null)
            {
                try
                {
                    var cdo = bgc.ClassDefaultObject?.Load();
                    var ci  = cdo?.GetOrDefault<FPackageIndex>("SplineConnector");
                    if (ci != null && !ci.IsNull && ci.Load() is UObject comp) chain.Add(comp);
                }
                catch { }
                try { bgc = bgc.SuperStruct?.Load() as UBlueprintGeneratedClass; }
                catch { bgc = null; }
            }
            if (chain.Count == 0) return null;

            UObject? Owner(string name) =>
                chain.FirstOrDefault(c => c.Properties.Any(p => p.Name.Text == name));
            T Get<T>(string name, T def)
            {
                var o = Owner(name);
                return o == null ? def : o.GetOrDefault(name, def);
            }

            var cls = new RailClass
            {
                PathMode      = EnumValue(Owner("PathMode"), "PathMode", 0),
                WorldTangents = Get("bWorldSpaceArcTangents", false),
                MinRadius     = Get("MinRadius", 100f),
                MaxRadius     = Get("MaxRadius", 100f),
                SampleRes     = Get("SurfaceSampleResolution", 100f),
            };
            if (cls.SampleRes <= 0) cls.SampleRes = 100;
            double radius = Get("SurfaceSampleRadiusOverride", 0f);
            if (radius <= 0)
                radius = (EnumValue(Owner("BuildFootprintShapeType"), "BuildFootprintShapeType", 1) & 0xFB) == 0
                    ? Get("BuildFootprintWidth", 0f) : Get("BuildFootprintCapsuleRadius", 0f);
            cls.SampleRadius = radius;

            var mcs = Owner("MeshConfigs")?.GetOrDefault<FStructFallback[]>("MeshConfigs") ?? [];
            foreach (var mc in mcs) cls.Configs.Add(ReadMeshConfig(mc));
            return cls;
        }

        private static readonly Dictionary<string, int> RailEnums = new()
        {
            ["EConnectorPathMode::Spline"] = 0,
            ["EConnectorPathMode::Arc"]    = 1,
            ["EConnectorPathMode::Biarc"]  = 2,
            ["ESplineFootprintShapeType::Box"]                = 0,
            ["ESplineFootprintShapeType::Capsule"]            = 1,
            ["ESplineFootprintShapeType::CapsuleWithBoxEnds"] = 2,
            ["ESplineFootprintShapeType::DualBoxes"]          = 3,
            ["ESplineFootprintShapeType::None"]               = 4,
            ["ESplineConnectorMeshMode::Spline"]    = 0,
            ["ESplineConnectorMeshMode::Interval"]  = 1,
            ["ESplineConnectorMeshMode::Points"]    = 2,
            ["ESplineConnectorMeshMode::Endpoints"] = 3,
            ["ESplineConnectorMeshMode::Boxes"]     = 4,
            ["ESplineConnectorMeshMode::Scale"]     = 5,
            ["ESplineMeshAxis::X"] = 0,
            ["ESplineMeshAxis::Y"] = 1,
            ["ESplineMeshAxis::Z"] = 2,
        };

        private static int EnumValue(IPropertyHolder? holder, string name, int def)
        {
            var prop = holder?.Properties.FirstOrDefault(p => p.Name.Text == name);
            var text = prop?.Tag?.GenericValue?.ToString();
            if (text == null) return def;
            return RailEnums.TryGetValue(text, out var v) ? v : def;
        }

        private RailMeshConfig ReadMeshConfig(FStructFallback mc)
        {
            var cfg = new RailMeshConfig();
            void AddMesh(FPackageIndex? idx)
            {
                if (idx == null || idx.IsNull) return;
                var mn = Unpath(ResolveMeshPath(idx));
                if (mn == null || Constants.IsHardbanned(mn)) return;
                cfg.Meshes.Add((Constants.NormaliseMeshName(mn), idx));
            }
            AddMesh(mc.GetOrDefault<FPackageIndex>("Mesh"));
            foreach (var idx in mc.GetOrDefault<FPackageIndex[]>("Meshes") ?? []) AddMesh(idx);

            var profile = mc.GetOrDefault<FName>("CollisionProfileName");
            var so = mc.GetOrDefault("SplineStartOffset", new FVector2D(0, 0));
            var eo = mc.GetOrDefault("SplineEndOffset",   new FVector2D(0, 0));
            var rt = mc.GetOrDefault("RelativeTransform", FTransform.Identity);
            var ss = mc.GetOrDefault<FStructFallback>("SurfaceSettings");

            cfg.Mode            = EnumValue(mc, "Mode", 0);
            cfg.Axis            = EnumValue(mc, "SplineMeshAxis", 0);
            cfg.CollisionOnly   = mc.GetOrDefault("bCollisionOnly", false);
            cfg.NoCollision     = profile.IsNone || profile.Text == "NoCollision";
            cfg.StartOffset2    = [so.X, so.Y];
            cfg.EndOffset2      = [eo.X, eo.Y];
            cfg.MinSplineLength = mc.GetOrDefault("MinSplineLength", 0f);
            cfg.Extend          = mc.GetOrDefault("bExtendSplineToMinLength", false);
            cfg.Interval        = mc.GetOrDefault("Interval", 100f);
            cfg.Evenly          = mc.GetOrDefault("bEvenlySpace", false);
            cfg.Center          = mc.GetOrDefault("bCenter", false);
            cfg.Fill            = mc.GetOrDefault("bFillRemainder", false);
            cfg.Scale           = mc.GetOrDefault("bScaleRemainder", false);
            cfg.StartOffset     = mc.GetOrDefault("StartOffset", 0f);
            cfg.EndOffset       = mc.GetOrDefault("EndOffset", 0f);
            cfg.MaxInstances    = mc.GetOrDefault("MaxInstances", 0);
            cfg.RelLoc          = [rt.Translation.X, rt.Translation.Y, rt.Translation.Z];
            cfg.RelRot          = TransformMath.QuaternionToMatrix(rt.Rotation.X, rt.Rotation.Y, rt.Rotation.Z, rt.Rotation.W);
            cfg.RelScale        = [rt.Scale3D.X, rt.Scale3D.Y, rt.Scale3D.Z];
            cfg.DisplayOnInvalid = mc.GetOrDefault("bDisplayOnInvalidPath", false);
            cfg.CopyFrom        = mc.GetOrDefault("CopyPlacementRangeFrom", -1);
            cfg.EndCap          = mc.GetOrDefault("bIsEndCap", false);
            cfg.EndCapSockets   = mc.GetOrDefault("bEndCapReactsToSockets", false);
            cfg.React           = mc.GetOrDefault("bReactToSurface", false);
            if (ss != null)
            {
                if (ss.GetOrDefault("bEnableSurfaceDeltaLowerBound", false))
                    cfg.Lower = ss.GetOrDefault("SurfaceDeltaLowerBound", 0f);
                if (ss.GetOrDefault("bEnableSurfaceDeltaUpperBound", false))
                    cfg.Upper = ss.GetOrDefault("SurfaceDeltaUpperBound", 0f);
                cfg.BothSides = ss.GetOrDefault("bRequireBothSidesWithinBounds", false);
            }
            if (cfg.EndCap && cfg.Meshes.Count > 0)
                cfg.CapLength = MeshLengthX(cfg.Meshes[0].idx);
            return cfg;
        }

        private static double MeshLengthX(FPackageIndex idx)
        {
            try
            {
                if (idx.Load<UObject>() is UStaticMesh sm && sm.RenderData?.Bounds is { } b)
                    return 2.0 * b.BoxExtent.X;
            }
            catch { }
            return 0;
        }

        // -- track ----------------------------------------------------------------------

        private sealed class Arc
        {
            public V3 Center, Axis1, Axis2;
            public double Radius, Angle, Length;
        }

        private readonly record struct V3(double X, double Y, double Z)
        {
            public static V3 operator +(V3 a, V3 b) => new(a.X + b.X, a.Y + b.Y, a.Z + b.Z);
            public static V3 operator -(V3 a, V3 b) => new(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
            public static V3 operator -(V3 a) => new(-a.X, -a.Y, -a.Z);
            public static V3 operator *(V3 a, double s) => new(a.X * s, a.Y * s, a.Z * s);
            public double Dot(V3 b) => X * b.X + Y * b.Y + Z * b.Z;
            public V3 Cross(V3 b) => new(Y * b.Z - Z * b.Y, Z * b.X - X * b.Z, X * b.Y - Y * b.X);
            public double Len => Math.Sqrt(Dot(this));
            public static V3 From(double[] a) => new(a[0], a[1], a[2]);
            public static V3 Col(double[,] m, int c) => new(m[0, c], m[1, c], m[2, c]);
            public static V3 Mul(double[,] m, V3 v) => new(
                m[0, 0] * v.X + m[0, 1] * v.Y + m[0, 2] * v.Z,
                m[1, 0] * v.X + m[1, 1] * v.Y + m[1, 2] * v.Z,
                m[2, 0] * v.X + m[2, 1] * v.Y + m[2, 2] * v.Z);
            public static V3 MulT(double[,] m, V3 v) => new(
                m[0, 0] * v.X + m[1, 0] * v.Y + m[2, 0] * v.Z,
                m[0, 1] * v.X + m[1, 1] * v.Y + m[2, 1] * v.Z,
                m[0, 2] * v.X + m[1, 2] * v.Y + m[2, 2] * v.Z);
        }

        private sealed class RailTrack
        {
            private readonly RailClass _cls;
            private readonly V3 _pos;
            private readonly double[,] _rot;
            public readonly Arc[]? Arcs;
            public readonly double Length;

            public RailTrack(double[] cPos, double[,] cRot, double[] tPos, double[,] tRot, RailClass cls)
            {
                _cls = cls; _pos = V3.From(cPos); _rot = cRot;
                var p2 = V3.MulT(cRot, V3.From(tPos) - _pos);
                var t2 = V3.MulT(cRot, V3.Col(tRot, 0));
                if (p2.X <= 0) return;
                Arcs = Biarc(new V3(0, 0, 0), new V3(1, 0, 0), p2, t2 * (1.0 / t2.Len));
                if (Arcs != null) Length = Arcs[0].Length + Arcs[1].Length;
            }

            private static Arc ComputeArc(V3 point, V3 tangent, V3 toEnd)
            {
                var a = new Arc();
                var normal = toEnd.Cross(tangent);
                var perp = tangent.Cross(normal);
                double denom = 2.0 * perp.Dot(toEnd);
                if (Math.Abs(denom) > 1e-6)
                {
                    double cdist = toEnd.Dot(toEnd) / denom;
                    a.Center = point + perp * cdist;
                    a.Radius = Math.Abs(perp.Len * cdist);
                    if (a.Radius > 1e-8)
                    {
                        var pc = point - a.Center;
                        var u = (pc - (toEnd + pc)) * (1.0 / a.Radius);
                        var v = (pc * 2.0 + toEnd) * (1.0 / a.Radius);
                        a.Angle = 2.0 * Math.Atan2(u.Len, v.Len);
                    }
                }
                else a.Center = point + toEnd * 0.5;
                a.Axis1 = point - a.Center;
                a.Axis2 = tangent * a.Radius;
                a.Length = a.Radius != 0 ? Math.Abs(a.Radius * a.Angle) : toEnd.Len;
                return a;
            }

            private static Arc[]? Biarc(V3 p1, V3 t1, V3 p2, V3 t2)
            {
                var v = p2 - p1;
                double vv = v.Dot(v);
                if (vv < 1e-4) return null;
                double vt = v.Dot(t1 + t2);
                double denom = 2.0 * (1.0 - t1.Dot(t2));
                double d;
                if (Math.Abs(denom) > 1e-4) d = (Math.Sqrt(vt * vt + denom * vv) - vt) / denom;
                else
                {
                    double vt2 = v.Dot(t2);
                    if (Math.Abs(vt) <= 1e-4 || Math.Abs(vt2) < 1e-9) return null;
                    d = vv / (4.0 * vt2);
                }
                var pm = (p1 + p2 + (t1 - t2) * d) * 0.5;
                var a1 = ComputeArc(p1, t1, pm - p1);
                var a2 = ComputeArc(p2, t2, pm - p2);
                if (d < 0)
                    foreach (var a in new[] { a1, a2 })
                    {
                        a.Angle = (a.Angle > 0 ? 2 * Math.PI : a.Angle < 0 ? -2 * Math.PI : 0) - a.Angle;
                        if (a.Radius != 0) a.Length = Math.Abs(a.Radius * a.Angle);
                    }
                a2.Axis2 = -a2.Axis2;
                return [a1, a2];
            }

            private V3 Local(double dist)
            {
                var (a1, a2) = (Arcs![0], Arcs[1]);
                dist = Math.Clamp(dist, 0, a1.Length + a2.Length);
                if (dist < a1.Length)
                {
                    double s = dist / a1.Length;
                    if (a1.Radius == 0) return a1.Center + a1.Axis1 * (1 - 2 * s);
                    return a1.Center + a1.Axis1 * Math.Cos(s * a1.Angle) + a1.Axis2 * Math.Sin(s * a1.Angle);
                }
                if (a2.Length < 1e-4) return a2.Center + a2.Axis1;
                double u = (dist - a1.Length) / a2.Length;
                if (a2.Radius == 0) return a2.Center + a2.Axis1 * (2 * u - 1);
                double ang = (1 - u) * a2.Angle;
                return a2.Center + a2.Axis1 * Math.Cos(ang) + a2.Axis2 * Math.Sin(ang);
            }

            private static double[,] DirMatrix(V3 d) =>
                TransformMath.RotationMatrix(Math.Atan2(d.Z, Math.Sqrt(d.X * d.X + d.Y * d.Y)) * 180 / Math.PI,
                                             Math.Atan2(d.Y, d.X) * 180 / Math.PI, 0);

            // World position and rotation at a distance along the track.
            public (V3 pos, double[,] rot) Frame(double dist)
            {
                var d = Local(Math.Min(dist + 0.5, Length)) - Local(Math.Max(dist - 0.5, 0));
                if (d.Dot(d) < 1e-12) d = new V3(1, 0, 0);
                var world = _pos + V3.Mul(_rot, Local(dist));
                var rot = _cls.WorldTangents ? DirMatrix(V3.Mul(_rot, d))
                                             : TransformMath.MatMul(_rot, DirMatrix(d));
                return (world, rot);
            }

            private bool PathValid() => Arcs!.All(a =>
                a.Radius == 0 || !(a.Radius < _cls.MinRadius || (_cls.MaxRadius > 0 && a.Radius > _cls.MaxRadius)));

            // (left, right) surface deltas, one per SurfaceSampleResolution.
            private List<(double l, double r)> Samples(LandscapeStitcher.HeightGrid? ground)
            {
                int n = (int)Math.Floor(Length / _cls.SampleRes + 0.5);
                var outp = new List<(double, double)>(n);
                for (int i = 0; i < n; i++)
                {
                    var (p, m) = Frame(i * _cls.SampleRes);
                    var side = V3.Col(m, 1) * _cls.SampleRadius;
                    double Delta(V3 q)
                    {
                        var gz = ground?.At(q.X, q.Y);
                        return gz == null || Math.Abs(gz.Value - q.Z) > TraceHalf ? double.MinValue : gz.Value - q.Z;
                    }
                    outp.Add((Delta(p - side), Delta(p + side)));
                }
                return outp;
            }

            private List<(double s, double e)> SurfaceRanges(double a, double b, RailMeshConfig c,
                                                             List<(double l, double r)> smp)
            {
                var outp = new List<(double, double)>();
                if (smp.Count == 0) return outp;
                double res = _cls.SampleRes;
                int last = smp.Count - 1;
                int i0 = Math.Min((int)Math.Floor(a / res + 0.5), last);
                int i1 = Math.Min((int)Math.Floor(b / res + 0.5), last);
                bool SideIn(double d) => c.Lower <= d && d <= c.Upper;
                bool Inside((double l, double r) s) => c.BothSides ? SideIn(s.l) && SideIn(s.r) : SideIn(s.l) || SideIn(s.r);
                double Cross(double d0, double d1)
                {
                    double bound = (d0 < c.Lower || d1 < c.Lower) ? c.Lower : c.Upper;
                    if (Math.Abs(d1 - d0) <= 1e-8 || d0 == double.MinValue || d1 == double.MinValue)
                        return bound < d1 ? 0 : 1;
                    return Math.Clamp((bound - d0) / (d1 - d0), 0, 1);
                }
                double[] Pick((double l, double r) p, (double l, double r) s, bool entering)
                {
                    var ts = new List<double>();
                    foreach (var (d0, d1) in new[] { (p.l, s.l), (p.r, s.r) })
                        if (entering ? SideIn(d1) && !SideIn(d0) : SideIn(d0) && !SideIn(d1))
                            ts.Add(Cross(d0, d1));
                    return ts.ToArray();
                }

                double? start = null;
                for (int i = i0; i <= i1; i++)
                {
                    var s = smp[i];
                    double pos = i * res;
                    bool cur = Inside(s);
                    if (i == i0) { if (cur) start = a; continue; }
                    bool prev = Inside(smp[i - 1]);
                    if (cur && !prev)
                    {
                        var ts = Pick(smp[i - 1], s, true);
                        double t = ts.Length == 0 ? 0 : c.BothSides ? ts.Max() : ts.Min();
                        start = Math.Max(a, pos - res + t * res);
                    }
                    else if (prev && !cur)
                    {
                        var ts = Pick(smp[i - 1], s, false);
                        double t = ts.Length == 0 ? 1 : c.BothSides ? ts.Min() : ts.Max();
                        double end = Math.Min(b, pos - res + t * res);
                        if (start != null && end > start) outp.Add((start.Value, end));
                        start = null;
                    }
                }
                if (start != null && b > start) outp.Add((start.Value, b));
                return outp;
            }

            // Overlapping reactive ranges: the lowest config index wins (0x140db5ff0 sweep).
            private static List<(double s, double e, int cfg, int arc)> Resolve(List<(double s, double e, int cfg, int arc)> rs)
            {
                var cuts = rs.SelectMany(r => new[] { r.s, r.e }).Distinct().OrderBy(x => x).ToList();
                var outp = new List<(double s, double e, int cfg, int arc)>();
                for (int k = 0; k + 1 < cuts.Count; k++)
                {
                    double x0 = cuts[k], x1 = cuts[k + 1];
                    if (x1 - x0 <= 1e-6) continue;
                    var cover = rs.Where(r => r.s <= x0 + 1e-6 && r.e >= x1 - 1e-6).ToList();
                    if (cover.Count == 0) continue;
                    var w = cover.MinBy(r => r.cfg);
                    if (outp.Count > 0 && outp[^1].cfg == w.cfg && outp[^1].arc == w.arc && Math.Abs(outp[^1].e - x0) < 1e-6)
                        outp[^1] = (outp[^1].s, x1, w.cfg, w.arc);
                    else outp.Add((x0, x1, w.cfg, w.arc));
                }
                return outp;
            }

            // (config, entry, is-spline): 23-float spline entries, 9-float transforms.
            public IEnumerable<(RailMeshConfig, double[], bool)> Build(LandscapeStitcher.HeightGrid? ground, bool back, bool front)
            {
                var cfgs = _cls.Configs;
                double L = Length, L1 = Arcs![0].Length;
                bool valid = PathValid();
                bool Active(RailMeshConfig c) => c.Meshes.Count > 0 && c.DisplayOnInvalid != valid
                                                 && !(c.React && !c.NoCollision);

                List<(double l, double r)>? smp = null;
                var ranges = new List<(double s, double e, int cfg, int arc)>();
                var reactive = new List<(double s, double e, int cfg, int arc)>();
                for (int ci = 0; ci < cfgs.Count; ci++)
                {
                    var c = cfgs[ci];
                    if (!Active(c) || c.CopyFrom >= 0) continue;
                    var bases = c.Mode == 0 ? new[] { (0.0, L1, 0), (L1, L, 1) } : new[] { (0.0, L, -1) };
                    var mine = new List<(double s, double e, int cfg, int arc)>();
                    foreach (var (a, b, arc) in bases)
                    {
                        if (c.React)
                        {
                            smp ??= Samples(ground);
                            foreach (var (s, e) in SurfaceRanges(a, b, c, smp)) mine.Add((s, e, ci, arc));
                        }
                        else if (b > a) mine.Add((a, b, ci, arc));
                    }
                    if (c.Mode == 0)
                        mine = mine.Where(r => !(c.CollisionOnly && r.e - r.s < Math.Max(c.MinSplineLength, 15)))
                                   .Where(r => c.MinSplineLength <= 0 || r.e - r.s >= c.MinSplineLength || c.Extend)
                                   .Select(r => c.MinSplineLength > 0 && r.e - r.s < c.MinSplineLength
                                                ? (r.s, r.s + c.MinSplineLength, r.cfg, r.arc) : r)
                                   .ToList();
                    (c.React ? reactive : ranges).AddRange(mine);
                }
                ranges.AddRange(Resolve(reactive));

                // end caps: a free track end inside a source range gets the cap mesh
                var caps = new List<(double s, double e, int cfg, int arc, bool rev)>();
                for (int ci = 0; ci < cfgs.Count; ci++)
                {
                    var c = cfgs[ci];
                    if (!Active(c) || !c.EndCap || c.CopyFrom < 0 || c.CapLength <= 0) continue;
                    bool bk = c.EndCapSockets && back, fr = c.EndCapSockets && front;
                    for (int k = 0; k < ranges.Count; k++)
                    {
                        var (s, e, cc, arc) = ranges[k];
                        if (cc != c.CopyFrom || e - s < c.CapLength) continue;
                        if (s != 0 || bk)
                        {
                            if (Math.Abs(e - L) < 1e-3 && !fr)
                            {
                                caps.Add((L - c.CapLength, L, ci, arc, false));
                                ranges[k] = (s, Math.Max(s, L - c.CapLength), cc, arc);
                            }
                        }
                        else
                        {
                            caps.Add((0, c.CapLength, ci, arc, true));
                            ranges[k] = (Math.Min(c.CapLength, e), e, cc, arc);
                        }
                    }
                }

                for (int ci = 0; ci < cfgs.Count; ci++)
                {
                    var c = cfgs[ci];
                    if (!Active(c) || c.CollisionOnly) continue;
                    var mine = ranges.Where(r => r.cfg == ci || (!c.EndCap && (r.cfg == c.CopyFrom
                                                 || (c.CopyFrom != -1 && c.CopyFrom == cfgs[r.cfg].CopyFrom))))
                                     .Select(r => (r.s, r.e, r.arc, rev: false))
                                     .Concat(caps.Where(r => r.cfg == ci).Select(r => (r.s, r.e, r.arc, r.rev)));
                    var relT = V3.From(c.RelLoc);
                    if (c.Mode == 0)
                    {
                        foreach (var (a, b, arc, rev) in mine)
                        {
                            double s0 = a + c.StartOffset, s1 = Math.Max(s0, b - c.EndOffset);
                            var (p0, m0) = Frame(s0);
                            var (p1, m1) = Frame(s1);
                            p0 += V3.Mul(_rot, relT); p1 += V3.Mul(_rot, relT);
                            double ln = b - a;
                            double r = arc is 0 or 1 ? Arcs[arc].Radius : 0;
                            double tl = r > 0 ? 4 * r * Math.Tan(ln / r / 4) : ln;
                            V3 t0 = V3.Col(m0, 0) * tl, t1 = V3.Col(m1, 0) * tl;
                            if (rev) (p0, p1, t0, t1) = (p1, p0, -t1, -t0);
                            yield return (c, [
                                p0.X, p0.Y, p0.Z, t0.X, t0.Y, t0.Z, p1.X, p1.Y, p1.Z, t1.X, t1.Y, t1.Z,
                                0, c.StartOffset2[0], c.StartOffset2[1], 1, 1,
                                0, c.EndOffset2[0], c.EndOffset2[1], 1, 1, c.Axis], true);
                        }
                    }
                    else if (c.Mode == 1 && c.Interval > 0)
                    {
                        int cap = c.MaxInstances > 0 ? c.MaxInstances : int.MaxValue, placed = 0;
                        foreach (var (a, b, arc, rev) in mine)
                        {
                            double start = a + c.StartOffset, span = b - a - (c.EndOffset + c.StartOffset);
                            int n = Math.Max(0, Math.Min((int)Math.Floor(span / c.Interval + 0.5),
                                                         Math.Min(MaxPerRange, cap - placed)));
                            double tail = b - c.EndOffset + c.Interval * 0.5;
                            double rem = tail - ((n - 0.5) * c.Interval + start);
                            if (c.Center) start += rem * 0.5;
                            double step = c.Evenly && n > 0 ? span / n : c.Interval;
                            var spots = Enumerable.Range(0, n).Select(i => (d: start + i * step, sx: 1.0)).ToList();
                            if (c.Fill && !c.Evenly && !c.Scale && rem > 1) spots.Add((tail - rem * 0.5, rem / c.Interval));
                            foreach (var (d, sx) in spots)
                            {
                                var (p, m) = Frame(d);
                                var pos = p + V3.Mul(m, relT);
                                var rot = TransformMath.MatMul(m, c.RelRot);
                                yield return (c, TransformMath.MakeEntry([pos.X, pos.Y, pos.Z],
                                    [c.RelScale[0] * sx, c.RelScale[1], c.RelScale[2]], rot), false);
                            }
                            placed += n;
                        }
                    }
                }
            }
        }
    }
}
