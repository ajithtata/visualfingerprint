"""
Command Line Interface (CLI) for Visual Fingerprint.

Usage:
  python -m visual_fingerprint.cli template --out frame.png
  python -m visual_fingerprint.cli register --image surface.jpg --name "Sample 1"
  python -m visual_fingerprint.cli scan --image mobile_photo.jpg
  python -m visual_fingerprint.cli scan-piece --image piece.jpg
  python -m visual_fingerprint.cli test-slices --image surface.jpg --rows 2 --cols 2
  python -m visual_fingerprint.cli list
"""

import argparse
import sys
import os
import cv2
import numpy as np

from visual_fingerprint.core.engine import VisualFingerprintEngine
from visual_fingerprint.template.generator import TemplateGenerator


def main():
    parser = argparse.ArgumentParser(
        prog="visual-fingerprint",
        description="Visual Fingerprint: Surface Micro-Texture PUF & Fragment Identification"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: template
    p_template = subparsers.add_parser("template", help="Generate printable marker frame template")
    p_template.add_argument("--out", type=str, default="marker_frame.png", help="Output file path")
    p_template.add_argument("--type", choices=["aruco", "dots"], default="aruco", help="Marker style")

    # Command: register
    p_reg = subparsers.add_parser("register", help="Register a marked surface area")
    p_reg.add_argument("--image", required=True, type=str, help="Path to surface image")
    p_reg.add_argument("--name", default="Surface Sample", type=str, help="Sample name/label")
    p_reg.add_argument("--mode", choices=["auto", "aruco", "rectangle", "direct"], default="auto", help="Detection mode")
    p_reg.add_argument("--db", default="fingerprints.db", type=str, help="Database path")

    # Command: scan
    p_scan = subparsers.add_parser("scan", help="Scan a surface or photo to identify its fingerprint")
    p_scan.add_argument("--image", required=True, type=str, help="Path to image")
    p_scan.add_argument("--fragment", action="store_true", help="Force fragment matching mode")
    p_scan.add_argument("--mode", choices=["auto", "aruco", "rectangle", "direct"], default="auto", help="Detection mode")
    p_scan.add_argument("--db", default="fingerprints.db", type=str, help="Database path")
    p_scan.add_argument("--out-vis", type=str, default=None, help="Save match visualization image to path")

    # Command: scan-piece
    p_piece = subparsers.add_parser("scan-piece", help="Scan a broken or cut piece of a surface")
    p_piece.add_argument("--image", required=True, type=str, help="Path to piece image")
    p_piece.add_argument("--db", default="fingerprints.db", type=str, help="Database path")
    p_piece.add_argument("--out-vis", type=str, default=None, help="Save match visualization image to path")

    # Command: test-slices
    p_test = subparsers.add_parser("test-slices", help="Register an image, slice it into N pieces, and verify all pieces")
    p_test.add_argument("--image", required=True, type=str, help="Path to surface image")
    p_test.add_argument("--rows", type=int, default=2, help="Number of row slices")
    p_test.add_argument("--cols", type=int, default=2, help="Number of col slices")
    p_test.add_argument("--db", default="test_slices.db", type=str, help="Test DB path")

    # Command: list
    p_list = subparsers.add_parser("list", help="List all registered visual fingerprints")
    p_list.add_argument("--db", default="fingerprints.db", type=str, help="Database path")

    # Command: delete
    p_del = subparsers.add_parser("delete", help="Delete a registered fingerprint")
    p_del.add_argument("--code", required=True, type=str, help="Fingerprint code to delete")
    p_del.add_argument("--db", default="fingerprints.db", type=str, help="Database path")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "template":
        if args.type == "aruco":
            tpl = TemplateGenerator.generate_aruco_framing_template()
        else:
            tpl = TemplateGenerator.generate_corner_dots_template()
        TemplateGenerator.save_template(tpl, args.out)
        print(f"[+] Printable template successfully saved to: {args.out}")

    elif args.command == "register":
        if not os.path.exists(args.image):
            print(f"[!] Error: Image file not found: {args.image}", file=sys.stderr)
            sys.exit(1)
            
        img = cv2.imread(args.image)
        if img is None:
            print(f"[!] Error: Could not decode image: {args.image}", file=sys.stderr)
            sys.exit(1)

        engine = VisualFingerprintEngine(db_path=args.db)
        res = engine.register(img, name=args.name, detection_mode=args.mode)
        
        print("=" * 60)
        print("           SURFACE FINGERPRINT REGISTERED           ")
        print("=" * 60)
        print(f" Name:            {res['name']}")
        print(f" Fingerprint Code:{res['code']}")
        print(f" Perceptual Hash: {res['hex_hash']}")
        print(f" Keypoints Count: {res['num_keypoints']}")
        print(f" Detection Mode:  {res['detection_method']}")
        print(f" Database ID:     {res['db_id']}")
        print("=" * 60)

    elif args.command == "scan":
        if not os.path.exists(args.image):
            print(f"[!] Error: Image not found: {args.image}", file=sys.stderr)
            sys.exit(1)
        img = cv2.imread(args.image)
        if img is None:
            print(f"[!] Error: Could not decode image: {args.image}", file=sys.stderr)
            sys.exit(1)

        engine = VisualFingerprintEngine(db_path=args.db)
        res = engine.scan(img, detection_mode=args.mode, is_fragment=args.fragment)

        print("=" * 60)
        if res["matched"]:
            print("                 MATCH CONFIRMED                    ")
            print("=" * 60)
            print(f" Fingerprint Code: {res['code']}")
            print(f" Registered Name:  {res['name']}")
            print(f" Confidence Score: {res['confidence'] * 100:.2f}%")
            print(f" Verified Inliers: {res['inliers']}")
            print(f" Scan Type:        {'Fragment / Broken Piece' if res['is_fragment'] else 'Full Area'}")
            if args.out_vis and "visualization" in res:
                cv2.imwrite(args.out_vis, res["visualization"])
                print(f"[+] Match visualization saved to: {args.out_vis}")
        else:
            print("                  NO MATCH FOUND                    ")
            print("=" * 60)
            if "candidate_code" in res:
                print(f" Candidate Code:   {res['candidate_code']}")
                print(f" Perceptual Hash:  {res['hex_hash']}")
            print(f" Message:          {res['message']}")
        print("=" * 60)

    elif args.command == "scan-piece":
        if not os.path.exists(args.image):
            print(f"[!] Error: Image not found: {args.image}", file=sys.stderr)
            sys.exit(1)
        img = cv2.imread(args.image)
        if img is None:
            print(f"[!] Error: Could not decode image: {args.image}", file=sys.stderr)
            sys.exit(1)

        engine = VisualFingerprintEngine(db_path=args.db)
        res = engine.scan_piece(img)

        print("=" * 60)
        if res["matched"]:
            print("         FRAGMENT MATCHED TO MASTER SURFACE         ")
            print("=" * 60)
            print(f" Master Code:      {res['code']}")
            print(f" Master Name:      {res['name']}")
            print(f" Confidence:       {res['confidence'] * 100:.2f}%")
            print(f" RANSAC Inliers:   {res['inliers']}")
            if args.out_vis and "visualization" in res:
                cv2.imwrite(args.out_vis, res["visualization"])
                print(f"[+] Fragment alignment overlay saved to: {args.out_vis}")
        else:
            print("             PIECE COULD NOT BE MATCHED             ")
            print("=" * 60)
            print(f" Message:          {res['message']}")
        print("=" * 60)

    elif args.command == "test-slices":
        if not os.path.exists(args.image):
            print(f"[!] Error: Image not found: {args.image}", file=sys.stderr)
            sys.exit(1)
        img = cv2.imread(args.image)
        if img is None:
            print(f"[!] Error: Could not decode image: {args.image}", file=sys.stderr)
            sys.exit(1)

        print(f"[*] Testing fragment identification with {args.rows}x{args.cols} pieces...")
        engine = VisualFingerprintEngine(db_path=args.db)
        reg_res = engine.register(img, name="Master Test Surface", detection_mode="direct")
        master_code = reg_res["code"]
        print(f"[+] Master Surface registered with code: {master_code}")

        h, w = img.shape[:2]
        step_r = h // args.rows
        step_c = w // args.cols

        total_pieces = args.rows * args.cols
        matched_pieces = 0

        for r in range(args.rows):
            for c in range(args.cols):
                y1, y2 = r * step_r, (r + 1) * step_r
                x1, x2 = c * step_c, (c + 1) * step_c
                piece = img[y1:y2, x1:x2]

                p_res = engine.scan_piece(piece)
                piece_id = f"Piece (row {r+1}, col {c+1})"
                if p_res["matched"] and p_res["code"] == master_code:
                    matched_pieces += 1
                    print(f"  [PASS] {piece_id}: Code = {p_res['code']} (Conf: {p_res['confidence']*100:.1f}%, Inliers: {p_res['inliers']})")
                else:
                    print(f"  [FAIL] {piece_id}: Failed to match (Msg: {p_res.get('message', 'mismatch')})")

        print("=" * 60)
        print(f"Result: {matched_pieces}/{total_pieces} pieces correctly identified with master code {master_code}")
        print("=" * 60)

    elif args.command == "list":
        engine = VisualFingerprintEngine(db_path=args.db)
        records = engine.db.list_fingerprints()
        print("=" * 70)
        print(f" {'ID':<4} | {'CODE':<24} | {'NAME':<18} | {'KEYPOINTS':<10}")
        print("-" * 70)
        for r in records:
            print(f" {r['id']:<4} | {r['code']:<24} | {(r['name'] or ''):<18} | {r['num_keypoints']:<10}")
        print("=" * 70)
        print(f" Total records: {len(records)}")

    elif args.command == "delete":
        engine = VisualFingerprintEngine(db_path=args.db)
        success = engine.db.delete_fingerprint(args.code)
        if success:
            print(f"[+] Fingerprint {args.code} deleted successfully.")
        else:
            print(f"[!] Fingerprint {args.code} not found in database.")


if __name__ == "__main__":
    main()
