"""Region-constrained ear texture sampling from observed semantic ear masks."""
import cv2
import numpy as np


def ear_sampling_layout(verts, masks, views, cameras, parser, inpainter=None):
    if parser is None:
        return {}
    face_ids = np.unique(np.concatenate([masks[k] for k in ('face', 'left_ear', 'right_ear')]))
    layouts = {}
    for view in views:
        cam = cameras.get(view.name)
        if cam is None:
            continue
        categories = parser.categories(view.image, cam.project(verts[face_ids])[0])
        layouts.setdefault(view.name, {})["_source_mask"] = (categories == 7) | (categories == 8)
        components = []
        for label in (7, 8):
            n, ids, stats, centers = cv2.connectedComponentsWithStats((categories == label).astype(np.uint8))
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] > .00005 * cam.width * cam.height:
                    x, y, w, h = stats[i, :4]
                    components.append((centers[i], np.array([x,y],float), np.array([w,h],float), ids == i))
        if inpainter is not None and components:
            # Complete only the surface hidden by the real ear in each photo.
            # Original ear pixels remain the source for the actual ear mesh.
            filled = view.image.copy()
            for _, _, _, observed_mask in components:
                fill_mask = cv2.dilate(observed_mask.astype(np.uint8), np.ones((9,9), np.uint8))*255
                filled = inpainter(filled, fill_mask)
            layouts[view.name]["_filled_image"] = filled
        eligible = {}
        for side in ('left', 'right'):
            region = np.asarray(masks.get(side + '_ear', []), int)
            if not len(region):continue
            ear = verts[region]
            if abs(view.yaw) <= 15 or np.sign(cam.position()[0]) == np.sign(np.median(ear[:,0])):
                eligible[side] = cam.project(ear)[0].mean(0)
        for side in ('left', 'right'):
            region = np.asarray(masks.get(side + '_ear', []), int)
            if not len(region) or not components:
                continue
            ear = verts[region]
            if abs(view.yaw) > 15 and np.sign(cam.position()[0]) != np.sign(np.median(ear[:,0])):
                continue
            projected = cam.project(ear)[0]
            lo = projected.min(0); size = projected.max(0) - lo
            if np.min(size) < 2:
                continue
            candidates = [c for c in components if side == min(eligible,
                          key=lambda s: np.linalg.norm(c[0] - eligible[s]))]
            if not candidates:continue
            # en BUYUK parca: en yakini secince kulak memesi altindaki kucuk bir parca gercek kulagi
            # yenip boyut kontrolunde reddediliyor, kulak eslemesiz kalip 'hayalet kulak' cikiyordu (Kisi 1 left90)
            center, source_lo, source_size, source_mask = max(candidates, key=lambda c: int(c[3].sum()))
            if np.linalg.norm(center - projected.mean(0)) > .2*cam.S:
                continue
            if np.min(source_size/size) < .25 or np.max(source_size/size) > 4:
                continue
            layouts.setdefault(view.name, {})[side] = dict(vertices=region, origin=lo,
                source_origin=source_lo, source_size=source_size, scale=source_size/size, source_mask=source_mask)
    return layouts


def refine_from_masks(verts, masks, views, cameras, layouts, faces=None):
    """Fit ear placement/size to observed ear bounds in multiple calibrated views."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    if not layouts:
        return verts, {"skipped": "No reliable semantic ear masks"}
    out=verts.copy(); report={}; by_name={v.name:v for v in views}
    for side in ('left','right'):
        ids=np.asarray(masks.get(side+'_ear', []), int)
        if not len(ids):continue
        ear=verts[ids]; center=ear.mean(0)
        outside=np.ones(len(verts),bool);outside[ids]=False
        distance=cKDTree(verts[outside]).query(ear)[0]
        u=np.clip(distance/.012,0,1);attachment=u*u*(3-2*u)
        terms=[]; angles=[]
        for name, parts in layouts.items():
            view=by_name[name]
            if side not in parts or abs(view.yaw)>50:
                continue
            part=parts[side]; source=part['source_origin']
            # The source component bounds are encoded by affine sampling layout.
            source_size=part['scale']*(cameras[name].project(ear)[0].max(0)-part['origin'])
            terms.append((cameras[name],np.r_[source,source+source_size],.5 if name.startswith('video') else 1.))
            angles.append(view.yaw)
        if len(terms)<2 or max(angles)-min(angles)<20:
            report[side]={'accepted':False,'reason':'insufficient angular coverage'};continue
        def residual(x, prior=True):
            moved=ear+attachment[:,None]*((ear-center)*(x[3]-1)+x[:3])
            rows=[]
            for cam,target,weight in terms:
                uv=cam.project(moved)[0]
                rows.extend((np.r_[uv.min(0),uv.max(0)]-target)/cam.S*1000*weight)
            if prior:rows.extend(np.r_[x[:3]/.02,(x[3]-1)/.2])
            return np.array(rows)
        initial=np.array([0.,0.,0.,1.])
        result=least_squares(residual,initial,bounds=([-.02,-.02,-.02,.8],[.02,.02,.02,1.3]),loss='soft_l1',f_scale=3)
        before=float(np.sqrt(np.mean(residual(initial,False)**2)))
        after=float(np.sqrt(np.mean(residual(result.x,False)**2)))
        accepted=after<before*.75 and after<5 and np.linalg.norm(result.x[:3])<.025
        report[side]=dict(accepted=bool(accepted),before_px=round(before,2),after_px=round(after,2),
                          translation_mm=np.round(result.x[:3]*1000,2).tolist(),scale=round(float(result.x[3]),3))
        if accepted:
            # Keep the attachment and all surrounding face/scalp vertices fixed.
            delta=attachment[:,None]*((ear-center)*(result.x[3]-1)+result.x[:3])
            candidate = out.copy()
            candidate[ids] += delta
            if faces is not None:
                affected = np.asarray(faces)[np.isin(faces, ids).any(1)]
                old_tri = out[affected]; new_tri = candidate[affected]
                old_n = np.cross(old_tri[:,1]-old_tri[:,0], old_tri[:,2]-old_tri[:,0])
                new_n = np.cross(new_tri[:,1]-new_tri[:,0], new_tri[:,2]-new_tri[:,0])
                area = np.linalg.norm(old_n, axis=1)
                valid = area > 1e-12
                if np.any((old_n[valid]*new_n[valid]).sum(1) <= 0) or np.any(np.linalg.norm(new_n[valid],axis=1) < area[valid]*.2):
                    report[side]["accepted"] = False
                    report[side]["reason"] = "Candidate would invert or collapse ear triangles"
                    continue
            out = candidate
    return out,report
